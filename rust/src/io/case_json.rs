// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! JSONC case reader: `docs/case-example.json` -> [`JsonCase`] -> [`LoweredCase`].
//!
//! Written from `docs/05-io-redesign.md` section 4.1 (the JSONC case format
//! decision) and `docs/case-example.json` (the format itself, read as data,
//! not as anyone's source). The mapping onto the solver's own control types
//! is `SPEC-LIT.md`'s §13.4 contract ("an unsupported setting is a loud
//! error naming the alternatives"), applied through [`crate::io::contract`]
//! exactly as `crate::io::case` and `crate::io::schemes` already apply it to
//! an OpenFOAM case - this reader calls the SAME parsing functions
//! ([`crate::io::schemes::parse_div`], `parse_grad`, `parse_sn_grad`,
//! [`crate::timescheme::DdtScheme::parse`], [`crate::io::case::LinearSolverKind::from_name`],
//! [`crate::io::case::Preconditioner::from_name`]) on the scheme strings a
//! JSONC case carries, so a case written either way is refused or accepted
//! for the same reasons. The patch-kind presets (wall/inlet/open) reproduce
//! the boundary conditions `crate::blockgen::write_case`'s `write_initial_fields`
//! gives an uncarved case's walls, inlet and open boundary - read there, not
//! copied from anywhere else. No GPL-licensed source was consulted.
//!
//! # Three layers
//!
//! 1. [`JsonCase`] and its fields mirror `docs/case-example.json` field for
//!    field, `#[serde(deny_unknown_fields)]` throughout, and derive
//!    [`schemars::JsonSchema`] so [`emit_schema`] is generated from the SAME
//!    types that parse the file - the two cannot disagree the way a
//!    hand-maintained schema and a hand-maintained reader can (the SU2
//!    failure mode `docs/05-io-redesign.md` section 4.1 names).
//! 2. [`read_case_jsonc`] strips comments and trailing commas
//!    ([`jsonc_parser`]) and deserialises through [`serde_path_to_error`], so
//!    a bad case names the JSON path (`patches[3].kind`) rather than just
//!    "invalid value".
//! 3. [`JsonCase::lower`] maps the parsed tree onto the solver's own control
//!    types - `crate::blockgen::BlockSpec`, `crate::io::case::TurbulenceControls`,
//!    `SolverControls`, `crate::timescheme::DdtScheme`, `crate::io::schemes::DivEntry`
//!    - plus the small new types this format needs and the old ones have no
//!    place for ([`RunControl`], [`LoweredScalarField`], [`LoweredVectorField`]).
//!
//! Patch resolution - both `patches[]` against a boundary's name and
//! `numerics.solvers[]` against an equation's name - is **first-match-wins in
//! file order**, via [`crate::io::regex::Regex`] (anchored both ends, same
//! engine `crate::io::dict::FoamDict::resolve` uses for a quoted OpenFOAM
//! key). A JSON object cannot carry that order, which is exactly why
//! `docs/05-io-redesign.md` section 4.1 point 1 makes both of them arrays.
//!
//! Wiring this into a driver (building an actual `HostMesh`, running the
//! solver) is the B3 agent's job, not this file's.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::blockgen::{BlockSpec, GradedAxis, PatchWindow};
use crate::error::{Error, IoContext, Result};
use crate::field::BcKind;
use crate::io::case::{
    compute_y_plus_lam, format_time_name, AlgorithmControls, CaseControls, LinearSolverKind,
    Preconditioner, SolverControls, TurbulenceControls, WallFunctionCoeffs,
};
use crate::io::contract::unsupported;
use crate::io::fields::PatchFieldSpec;
use crate::io::regex::Regex;
use crate::io::schemes::{parse_div, parse_grad, parse_sn_grad, DivEntry};
use crate::fv::{GradScheme, SnGradScheme};
use crate::momentum::{BuoyancyCoeffs, BuoyancyForm};
use crate::scalar_transport::ScalarTransportCoeffs;
use crate::timescheme::DdtScheme;
use crate::energy::PrtModel;
use crate::{Label, Scalar, Vec3};

use crate::types::GeomPoint;

// ==========================================================================
//  1. The JSON tree - mirrors docs/case-example.json field for field
// ==========================================================================

/// The whole case file. `$schema` is accepted and ignored - it points a
/// human's editor at [`emit_schema`]'s output, and carries no information the
/// reader needs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonCase {
    #[serde(rename = "$schema", default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    pub name: String,
    pub mesh: JsonMesh,
    pub physics: JsonPhysics,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turbulence: Option<JsonTurbulence>,
    /// ORDERED, matched first-to-last - section 4.1 point 1. A JSON object's
    /// keys cannot carry this, which is the entire reason this is an array of
    /// `{match, ...}` records rather than a `{"pattern": {...}}` map.
    pub patches: Vec<JsonPatchRule>,
    pub initial: JsonInitial,
    pub numerics: JsonNumerics,
    pub run: JsonRun,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<JsonOutput>,
    /// SPEC-LIT §18/§31: volumetric sources. Empty (the default) is every
    /// case this reader has ever built. See [`JsonSource`] for what a JSONC
    /// case can say that the OpenFOAM `constant/fvSources` route
    /// ([`crate::sources::read_sources`]) cannot express and vice versa.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<JsonSource>,
    /// SPEC-LIT 105.12: a prescribed motion of the mesh's points. Absent (the
    /// default) is every case this reader has ever built; a case without it
    /// lowers, serialises and runs exactly as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motion: Option<JsonMotion>,
    /// SPEC-LIT §137.2: the parcel model (`crate::io::case_parcels`). Absent
    /// (the default) is every case this reader has ever built; present, it
    /// lowers to [`LoweredCase::parcels`], `ofgpu-lowmach` runs it (§137.10)
    /// and every other driver refuses the case (§137.6).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parcels: Option<crate::io::case_parcels::JsonParcels>,
    /// SPEC-LIT §137.2: the species set (`crate::io::case_chem`). Absent
    /// (the default) is every case this reader has ever built; present, the
    /// three blocks lower to [`LoweredCase::chem`] and every driver refuses
    /// the case until CHR-12b wires `ofgpu-lowmach` (§137.7).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub species: Option<crate::io::case_chem::JsonSpecies>,
    /// SPEC-LIT §137.2: the mechanism, the thermo set and the integrator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chemistry: Option<crate::io::case_chem::JsonChemistry>,
    /// SPEC-LIT §137.2: the combustion closure (§134).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub combustion: Option<crate::io::case_chem::JsonCombustion>,
    /// SPEC-LIT §137.2: the radiation block (`crate::io::case_rad`). Absent
    /// (the default) is every case this reader has ever built; present, it
    /// lowers to [`LoweredCase::radiation`], `ofgpu-lowmach` runs it (P1 or
    /// fvDOM, §137.8) and every other driver refuses the case.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radiation: Option<crate::io::case_rad::JsonRadiation>,
    /// SPEC-LIT §157.4: the `dust` block (`crate::io::case_dust`), the
    /// DST-06 equivalent-gas charge beside a `combustion.model` FSC/TFC.
    /// Absent (the default) is every case this reader has ever built;
    /// present, it lowers to [`LoweredCase::dust`] and every driver but
    /// `ofgpu-lowmach` refuses the case by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dust: Option<crate::io::case_dust::JsonDust>,
    /// SPEC-LIT §158.8: the one-domain opening vent (DST-09). Absent is every
    /// case this reader has built; present, it lowers to
    /// [`LoweredCase::vent`] and every driver but `ofgpu-compressible`
    /// refuses the case by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vent: Option<crate::dust::vent::JsonVent>,
    /// SPEC-LIT §20.12: the two phases of an `ofgpu-vof` case
    /// (`crate::io::case_vof`). Absent (the default) is every case this
    /// reader has ever built; present, it lowers to [`LoweredCase::vof`] and
    /// every driver but `ofgpu-vof` refuses the case by name. In such a case
    /// `initial.p`, `patches[].p` and a region's `p` are `p_rgh`, in Pa.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vof: Option<crate::io::case_vof::JsonVof>,
    /// SPEC-LIT §158.10: the directory of the case FILE, which a relative
    /// `mesh.path` resolves against. Set by [`read_case_jsonc`]; `None` from
    /// [`read_case_jsonc_str`] and never serialised.
    #[serde(skip)]
    pub base_dir: Option<std::path::PathBuf>,
}

/// One `sources[]` entry - SPEC-LIT §18's registry, reached from JSONC.
///
/// *DESIGN.* `constant/fvSources` (SPEC-LIT §18, [`crate::sources::read_sources`])
/// already has six term kinds over a box/sphere/all-cells selector; this is
/// deliberately not a second copy of that whole surface. It exists because a
/// PERIODIC case (SPEC-LIT §31.1) has no inlet to prescribe a mass flow from,
/// so the only way left to drive it is a momentum source, and JSONC had no
/// way to say one at all - not even the uniform, whole-domain case a periodic
/// channel needs. `momentumSource` is that one case, reusing
/// [`crate::sources::SourceTerm::BodyForce`] and
/// [`crate::sources::CellSelector::All`] exactly as the OpenFOAM route would
/// build them for `selection all`. A JSONC case that wants a ZONED source
/// (a heat release in a box, say) still has no JSONC way to ask for one -
/// extending this enum with `box`/`sphere` selectors is future work, not a
/// gap this closes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "camelCase", deny_unknown_fields)]
pub enum JsonSource {
    MomentumSource {
        /// Which equation the body force acts on. A body force is a VECTOR
        /// (SPEC-LIT §18's [`crate::sources::SourceTerm::BodyForce`] doc) and
        /// only the momentum equation has a direction for it to point in, so
        /// `"U"` is the only value [`JsonCase::lower`] accepts - present
        /// anyway, spelled out, rather than assumed silently, exactly as the
        /// OpenFOAM `constant/fvSources` route requires a `field` entry.
        field: String,
        #[serde(rename = "bodyForce")]
        body_force: [f64; 3],
    },

    /// SPEC-LIT §35.1: the bulk-temperature thermostat, a volumetric
    /// proportional controller on the domain's own volume-mean `T`. Always
    /// corrects `T` and always acts over the whole mesh - see
    /// [`crate::sources::Thermostat`]'s own doc for why. `tau` omitted
    /// defaults to the domain's flow-through time
    /// ([`crate::sources::flow_through_time`]).
    ///
    /// `weighting` (SPEC-LIT §35.3) says how the controller DISTRIBUTES the
    /// total power it asks for: `"uniform"`, the default, spreads it by
    /// volume, and `"massFlux"` spreads it by the local streamwise mass flux
    /// `rho u . e_hat`, which is what the periodic-fully-developed
    /// decomposition actually calls for. `direction` gives `e_hat`; omitted,
    /// it is taken from the mesh's single cyclic pair, and a mesh with none
    /// or with several is a §13.4 error rather than a guess.
    Thermostat {
        target: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tau: Option<f64>,
        /// SPEC-LIT §35.3. Omitted is `"uniform"` - deliberately, so every
        /// measurement already recorded with the uniform form stays
        /// reproducible bit for bit (§35.3.6).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weighting: Option<String>,
        /// SPEC-LIT §35.3.5's `e_hat`. Only meaningful with
        /// `"weighting": "massFlux"`; given alongside `"uniform"` it is a
        /// §13.4 error, since uniform has no direction to use and reading it
        /// and ignoring it is exactly the silent drop §13.4 forbids.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        direction: Option<[f64; 3]>,
    },
}

/// The `motion` block - SPEC-LIT 105.12. One rule per boundary patch (every
/// patch of the mesh named exactly once, which `MeshMotion::new` checks) and
/// the `move` patches whose velocity condition is the moving wall's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonMotion {
    pub patches: Vec<JsonPatchMotion>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub walls: Vec<String>,
}

/// One `motion.patches[]` entry, tagged on `rule`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "rule", rename_all = "lowercase", deny_unknown_fields)]
pub enum JsonPatchMotion {
    Fixed { patch: String },
    Slide { patch: String },
    Move { patch: String, law: JsonDisplacement },
}

/// A displacement from the rest position, tagged on `kind`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum JsonDisplacement {
    Linear { velocity: [f64; 3] },
    Sine { amplitude: [f64; 3], period: f64 },
}

/// The `motion` block, lowered onto the rule table of
/// `crate::mesh::motion::MeshMotion::new` - SPEC-LIT 105.12.
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredMotion {
    pub rules: Vec<(String, crate::mesh::motion::PatchMotion)>,
    pub walls: Vec<String>,
}

impl LoweredMotion {
    /// The rule table in the borrowed form `MeshMotion::new` takes.
    pub fn rule_table(&self) -> Vec<(&str, crate::mesh::motion::PatchMotion)> {
        self.rules.iter().map(|(n, r)| (n.as_str(), *r)).collect()
    }

    /// The wall names in the borrowed form `MeshMotion::wall_faces` takes.
    pub fn wall_names(&self) -> Vec<&str> {
        self.walls.iter().map(String::as_str).collect()
    }
}

impl JsonMotion {
    /// SPEC-LIT 105.12. Refuses by name a law that moves nothing and a sine
    /// law without a positive, finite period; which patches exist and how
    /// their rules combine is `MeshMotion::new`'s to refuse.
    pub fn lower(&self) -> Result<LoweredMotion> {
        use crate::mesh::motion::{Displacement, PatchMotion};
        let v = |a: [f64; 3]| Vec3::new(a[0] as Scalar, a[1] as Scalar, a[2] as Scalar);
        let mut rules = Vec::with_capacity(self.patches.len());
        for (i, p) in self.patches.iter().enumerate() {
            let (name, rule) = match p {
                JsonPatchMotion::Fixed { patch } => (patch, PatchMotion::Fixed),
                JsonPatchMotion::Slide { patch } => (patch, PatchMotion::Slide),
                JsonPatchMotion::Move { patch, law } => {
                    let d = match *law {
                        JsonDisplacement::Linear { velocity } => {
                            Displacement::Linear { velocity: v(velocity) }
                        }
                        JsonDisplacement::Sine { amplitude, period } => {
                            if !(period > 0.0) || !period.is_finite() {
                                return Err(Error::Config(format!(
                                    "motion.patches[{i}].law.period is {period}; a sine law needs \
                                     a positive, finite period (SPEC-LIT 105.12)"
                                )));
                            }
                            Displacement::Sine { amplitude: v(amplitude), period: period as Scalar }
                        }
                    };
                    if d.direction().mag() == 0.0 {
                        return Err(Error::Config(format!(
                            "motion.patches[{i}].law moves nothing (its direction is zero); a \
                             patch that does not move is `fixed` (SPEC-LIT 105.12)"
                        )));
                    }
                    (patch, PatchMotion::Move(d))
                }
            };
            rules.push((name.clone(), rule));
        }
        Ok(LoweredMotion { rules, walls: self.walls.clone() })
    }
}

// ---- mesh ----------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum MeshKind {
    Cartesian,
    /// SPEC-LIT §158.10: the mesh is a polyMesh read from disk
    /// (`mesh.path`), not one the reader builds from `bounds`, `cells` and
    /// `boundaries`.
    Polymesh,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(deny_unknown_fields)]
pub struct JsonBounds {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl JsonBounds {
    /// True exactly for the all-zero default - what `mesh.bounds` is when the
    /// case does not state it (SPEC-LIT §158.10).
    pub fn is_unset(&self) -> bool {
        *self == Self::default()
    }
}

/// Which patch each of the six box faces belongs to, `-x +x -y +y -z +z` -
/// [`crate::blockgen::BlockSpec`]'s own slot order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(deny_unknown_fields)]
pub struct JsonBoundaries {
    pub xmin: String,
    pub xmax: String,
    pub ymin: String,
    pub ymax: String,
    pub zmin: String,
    pub zmax: String,
}

impl JsonBoundaries {
    /// True exactly for the default, six empty strings - what
    /// `mesh.boundaries` is when the case does not state it (SPEC-LIT
    /// §158.10).
    pub fn is_unset(&self) -> bool {
        *self == Self::default()
    }
}

/// True for the all-zero `mesh.cells` - what it is when the case does not
/// state it (SPEC-LIT §158.10).
fn cells_unset(c: &[u32; 3]) -> bool {
    *c == [0, 0, 0]
}

/// A rectangular window carved out of one box face, replacing the
/// `PatchWindow` workaround `docs/05-io-redesign.md` section 4.1's opening
/// comment complains about: here it is just a region.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonRegion {
    pub name: String,
    /// Which `JsonBoundaries` face this window is cut from: `xmin`, `xmax`,
    /// `ymin`, `ymax`, `zmin` or `zmax`.
    pub on: String,
    pub shape: JsonShape,
}

/// Internally tagged on `kind`, so today's one variant already carries its
/// own `oneOf`/`const` discriminator in [`emit_schema`]'s output and a second
/// shape (`cylinder`, say) is additive.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum JsonShape {
    Box { min: [f64; 3], max: [f64; 3] },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonMesh {
    pub kind: MeshKind,
    /// Required with `kind: "cartesian"`, refused with `"polymesh"`
    /// (SPEC-LIT §158.10); absent reads as the all-zero default.
    #[serde(default, skip_serializing_if = "JsonBounds::is_unset")]
    pub bounds: JsonBounds,
    /// Cell counts along `x, y, z`. Required with `kind: "cartesian"`,
    /// refused with `"polymesh"` (SPEC-LIT §158.10).
    #[serde(default, skip_serializing_if = "cells_unset")]
    pub cells: [u32; 3],
    /// Required with `kind: "cartesian"`, refused with `"polymesh"`
    /// (SPEC-LIT §158.10).
    #[serde(default, skip_serializing_if = "JsonBoundaries::is_unset")]
    pub boundaries: JsonBoundaries,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regions: Vec<JsonRegion>,
    /// Per-axis grading toward the axis's own two ends, lowered onto
    /// [`crate::blockgen::GradedAxis`] exactly as `blockgen`'s own cases use
    /// it (`src/blockgen.rs`'s `case_block_spec`, e.g. the channel case's
    /// `b.y.expansion = 20.0; b.y.two_sided = true;`). Absent entirely, or an
    /// axis absent from it, keeps that axis uniform - the pre-grading
    /// behaviour this reader had before, bit for bit (see
    /// `a_case_without_grading_lowers_to_the_same_mesh_as_before`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grading: Option<JsonGrading>,
    /// SPEC-LIT §31.1: cyclic pairs, each naming two of the six `boundaries`
    /// values. Empty (the default) is the ordinary, uncoupled mesh this
    /// reader has always built. See [`JsonCyclicPair`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cyclic: Vec<JsonCyclicPair>,
    /// SPEC-LIT 119.3: presence makes the case a WEDGE - the block is the
    /// (r, z) block of the 119.0 mesh (`x` the radius, `z` the axis through
    /// `x = 0, y = 0`, `y` the one-cell circumferential direction) and
    /// `angle` is the FULL wedge angle in degrees, stated once, here. The
    /// reader lowers the case onto `crate::blockgen::WedgeSpec` and refuses
    /// everything a wedge mesh cannot say (its refusal list, each a §13.4
    /// error naming the JSON path and this section). Absent: the case
    /// lowers exactly as before, and no boundary may resolve to a `wedge`
    /// rule - a box has no wedge sides.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wedge: Option<JsonWedge>,
    /// SPEC-LIT 157.3: presence makes the case a 1-D SPHERICAL SECTOR - the
    /// REDUCED dust gates' mesh (DST-07). The x axis is the radius
    /// (`bounds.max[0]` = R, `cells[0]` the uniform cell count), `xmin`
    /// names the APEX, which has no faces exactly like a wedge pipe's axis,
    /// `xmax` the outer square and ymin/ymax/zmin/zmax the four sides. The
    /// reader lowers the case onto `crate::dust::gatemesh::SectorSpec` and
    /// refuses everything a sector mesh cannot say (each a §13.4 error
    /// naming the JSON path and SPEC-LIT 157.3). Absent: the case lowers
    /// exactly as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sector: Option<JsonSector>,
    /// SPEC-LIT §158.10: with `kind: "polymesh"`, the directory that holds
    /// `constant/polyMesh` (the `constant` or `polyMesh` directory itself is
    /// accepted too). A relative path resolves against the case file's
    /// directory; an absolute path is used as is. Refused with
    /// `kind: "cartesian"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

/// [`JsonMesh::wedge`]'s one entry - SPEC-LIT 119.3. `angle` is the FULL
/// wedge angle in degrees, finite and strictly between 0 and 180 (checked
/// in [`build_block`], naming this path).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonWedge {
    pub angle: f64,
}

/// [`JsonMesh::sector`]'s one entry - SPEC-LIT 157.3. `angle` is the FULL
/// angle between opposite side faces in degrees (finite, in `(0, 90]`),
/// `fineRadius` the uniform spacing's end `r_f` in m (`0 < r_f <
/// bounds.max[0]`) and `growth` the ratio of successive radial spacings
/// beyond `r_f` (finite, in `[1, 1.2]`) - each checked with its JSON path
/// named, in [`JsonCase::lower`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct JsonSector {
    pub angle: f64,
    pub fine_radius: f64,
    pub growth: f64,
}

/// One `mesh.cyclic[]` entry - SPEC-LIT §31.1. `a` and `b` are two of the six
/// `mesh.boundaries` values, and must name the two opposite slots of one
/// axis (`xmin`/`xmax`, `ymin`/`ymax` or `zmin`/`zmax`) - `build_block`
/// checks that, not this type.
///
/// `transform` takes only `"translate"` - the transform
/// [`crate::blockgen::BlockSpec::set_cyclic_axis`] knows how to build a
/// pairing from, implied by the block's own extent along that axis. A
/// rotational pair (`"rotate"`, with an axis and an angle) needs a different
/// face-matching search and a vector transform on `Sf` that nothing here
/// implements yet, so it deserialises fine (it is a *known* setting) and is
/// refused in `build_block` with a SPEC-LIT §13.4 error naming `translate` -
/// exactly like any other recognised-but-unimplemented setting, not a parse
/// failure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonCyclicPair {
    pub a: String,
    pub b: String,
    pub transform: String,
}

/// [`JsonMesh::grading`]'s three optional per-axis entries. A missing axis is
/// uniform; a present one is validated and lowered by
/// [`apply_axis_grading`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct JsonGrading {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x: Option<JsonGradingAxis>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub y: Option<JsonGradingAxis>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub z: Option<JsonGradingAxis>,
}

/// One axis's worth of [`crate::blockgen::GradedAxis`] grading:
/// `expansion` is the ratio `GradedAxis::expansion` documents (last cell over
/// first for one-sided, centre over wall for `twoSided`) and must be
/// strictly positive - `0` or negative is not a cell-size ratio for any
/// mesh, checked in [`apply_axis_grading`] rather than left for `blockgen` to
/// silently degenerate to uniform (`GradedAxis::default`'s own `!(r > 0)`
/// guard exists so a bad ratio never produces NaN coordinates, not so a bad
/// case file goes unnoticed - SPEC-LIT §13.4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct JsonGradingAxis {
    pub expansion: f64,
    /// `true`: grade symmetrically toward BOTH ends of the axis (a channel's
    /// two walls); `false` (the default - most cases graded toward only one
    /// end, e.g. a pipe's single wall or a boundary layer growing off one
    /// plate, name that explicitly rather than leaving it to a default that
    /// silently picks a physical setup for them): one-sided, `hi`'s cell
    /// `expansion` times `lo`'s.
    #[serde(default)]
    pub two_sided: bool,
}

// ---- physics ---------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonFluid {
    pub nu: f64,
    #[serde(rename = "Pr")]
    pub pr: f64,
    #[serde(rename = "Prt")]
    pub prt: f64,
    /// SPEC-LIT S37.4: which closure supplies `Pr_t` in S26's
    /// `k_eff = k + rho cp nu_t/Pr_t` - `"constant"` (the default, and what
    /// `Prt` above means on its own) or `"KaysCrawford"` (where `Prt` above
    /// is read as `Pr_t_inf`, the free-stream asymptote). A free string
    /// rather than an enum, for the same reason `turbulence.model` is one:
    /// an unrecognised spelling has to reach [`crate::energy::PrtModel::parse`]
    /// and come back as a S13.4 error NAMING the alternatives, not as
    /// serde's "unknown variant".
    #[serde(rename = "PrtModel", default, skip_serializing_if = "Option::is_none")]
    pub prt_model: Option<String>,
    /// SPEC-LIT §38.7: which closure supplies the LAMINAR viscosity, and its
    /// coefficients. Absent means `Newtonian`, which is `nu` above and is
    /// bitwise the pre-§38 momentum equation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rheology: Option<JsonRheology>,
    #[serde(rename = "TRef")]
    pub t_ref: f64,
    /// Thermal expansion coefficient [1/K] - read only under
    /// `physics.buoyancy "boussinesq"`, SPEC-LIT 121.7. There is no default:
    /// `1/T_ref` is the ideal-gas value, a liquid's is an order of magnitude
    /// smaller, and the reader is not entitled to pick one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beta: Option<f64>,
}

/// `physics.fluid.rheology` - SPEC-LIT §38.
///
/// Every coefficient is in the literature's DYNAMIC units and the block
/// carries its own `rho` [kg/m³], because §5's momentum equation is
/// KINEMATIC and the conversion cannot be guessed (§38.4). `rho` is required
/// for every non-Newtonian model.
///
/// The coefficients are `Option` and the model is a free string on purpose.
/// The string has to reach [`crate::rheology::RheologyModel::parse`] and come
/// back as a §13.4 error NAMING the six spellings, not as serde's "unknown
/// variant"; and the options are what let [`JsonCase::lower`] tell "the case
/// wrote tau0" from "the case did not", so a coefficient the named model does
/// not read is REFUSED rather than dropped. That check is
/// [`crate::rheology::RheologyCoeffs::read_keys`], shared verbatim with the
/// OpenFOAM reader so there is one §13.4 contract and not two.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonRheology {
    /// `Newtonian`, `powerLaw`, `CrossPowerLaw`, `BirdCarreau`,
    /// `HerschelBulkley` or `Casson`.
    pub model: String,
    /// Density [kg/m³] - required for every non-Newtonian model (§38.4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rho: Option<f64>,
    /// Zero-shear viscosity [Pa s].
    #[serde(default, rename = "mu0", skip_serializing_if = "Option::is_none")]
    pub mu0: Option<f64>,
    /// Infinite-shear viscosity [Pa s].
    #[serde(default, rename = "muInf", skip_serializing_if = "Option::is_none")]
    pub mu_inf: Option<f64>,
    /// Casson's plastic viscosity [Pa s].
    #[serde(default, rename = "muC", skip_serializing_if = "Option::is_none")]
    pub mu_c: Option<f64>,
    /// Consistency [Pa s^n].
    #[serde(default, rename = "K", skip_serializing_if = "Option::is_none")]
    pub k: Option<f64>,
    /// Power-law index [-].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<f64>,
    /// Time constant [s].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda: Option<f64>,
    /// Cross's exponent, or Carreau-Yasuda's `a` [-].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub a: Option<f64>,
    /// Yield stress [Pa].
    #[serde(default, rename = "tau0", skip_serializing_if = "Option::is_none")]
    pub tau0: Option<f64>,
    /// Papanastasiou's regularisation parameter [s] - §38.3. A NUMERICAL
    /// parameter, and printed as one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub m: Option<f64>,
    /// Clip on the apparent viscosity [Pa s].
    #[serde(default, rename = "muMin", skip_serializing_if = "Option::is_none")]
    pub mu_min: Option<f64>,
    #[serde(default, rename = "muMax", skip_serializing_if = "Option::is_none")]
    pub mu_max: Option<f64>,
    /// Floor on `gdot` before any divide or power [1/s] - §38.3.
    #[serde(default, rename = "gammaDotFloor", skip_serializing_if = "Option::is_none")]
    pub gamma_dot_floor: Option<f64>,
    /// Elementwise relaxation of the viscosity fixed point - §38.5(iv).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relax: Option<f64>,
}

impl JsonRheology {
    /// The key/value pairs the case actually wrote, in the vocabulary
    /// [`crate::rheology::RheologyCoeffs::read_keys`] speaks.
    fn stated(&self) -> Vec<(&'static str, f64)> {
        let mut v = Vec::new();
        let mut push = |k: &'static str, o: Option<f64>| {
            if let Some(x) = o {
                v.push((k, x));
            }
        };
        push("rho", self.rho);
        push("mu0", self.mu0);
        push("muInf", self.mu_inf);
        push("muC", self.mu_c);
        push("K", self.k);
        push("n", self.n);
        push("lambda", self.lambda);
        push("a", self.a);
        push("tau0", self.tau0);
        push("m", self.m);
        push("muMin", self.mu_min);
        push("muMax", self.mu_max);
        push("gammaDotFloor", self.gamma_dot_floor);
        push("relax", self.relax);
        v
    }

    /// Resolve to [`crate::rheology::RheologyCoeffs`] under §13.4's contract.
    pub fn lower(&self) -> Result<crate::rheology::RheologyCoeffs> {
        use crate::rheology::RheologyCoeffs;

        let mut c = RheologyCoeffs {
            model: crate::rheology::RheologyModel::parse(
                "physics.fluid.rheology.model",
                &self.model,
            )?,
            ..RheologyCoeffs::default()
        };
        let stated = self.stated();

        if c.is_newtonian() {
            if let Some((k, _)) = stated.first() {
                return Err(Error::Config(format!(
                    "physics.fluid.rheology.{k} is set but the model is \
                     `{}`, so it would be read by nothing (SPEC-LIT 13.4). \
                     Name one of: {}",
                    self.model,
                    crate::rheology::RheologyModel::NAMES[1..].join(", ")
                )));
            }
            return Ok(c);
        }

        let present: Vec<String> = stated.iter().map(|(k, _)| (*k).to_string()).collect();
        c.read_keys(&present, "physics.fluid.rheology", |key| {
            stated.iter().find(|(k, _)| *k == key).map(|(_, v)| v.to_string())
        })?;
        c.validate("physics.fluid.rheology")?;
        Ok(c)
    }
}

/// The two body-force forms a case can name - SPEC-LIT §9's density ratio
/// and §121's Boussinesq, lowered through
/// [`crate::momentum::BuoyancyForm::lower`]. `boussinesq` runs when the case
/// carries a `beta` for it (§121.7); see [`Self::name`] for the spelling the
/// lowering contract hands on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub enum BuoyancyModel {
    DensityRatio,
    Boussinesq,
}

impl BuoyancyModel {
    /// The serde spelling, as the case wrote it. Every lowering route hands
    /// this to [`crate::momentum::BuoyancyForm::lower`], so the four case
    /// formats share one §13.4 contract instead of four.
    pub fn name(self) -> &'static str {
        match self {
            Self::DensityRatio => "densityRatio",
            Self::Boussinesq => "boussinesq",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonPhysics {
    pub gravity: [f64; 3],
    pub fluid: JsonFluid,
    pub buoyancy: BuoyancyModel,
    /// SPEC-LIT §122.6: the perfect gas of §122.1. Absent (the default) is
    /// every case this reader has ever built; present, it lowers to
    /// [`LoweredCase::compressible`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compressible: Option<JsonCompressible>,
}

/// `physics.compressible` - SPEC-LIT §122.6, the JSONC statement of §122.1's
/// gas: `gamma` and `W` state it, a stated `cp` must agree with (122.5) to
/// `1e-6` relative, `Pr` defaults to 0.71, and `pOperating` (§122.2's
/// `p_op`, Pa) has no default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonCompressible {
    pub gamma: f64,
    /// Molar mass, kg/mol.
    #[serde(rename = "W")]
    pub w: f64,
    /// J/(kg K); checked against (122.5), never used in its place.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cp: Option<f64>,
    #[serde(rename = "Pr", default, skip_serializing_if = "Option::is_none")]
    pub pr: Option<f64>,
    pub viscosity: JsonViscosity,
    #[serde(rename = "pOperating")]
    pub p_operating: f64,
}

/// `physics.compressible.viscosity` - (122.6) or a constant `mu`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "model", deny_unknown_fields)]
pub enum JsonViscosity {
    #[serde(rename = "sutherland")]
    Sutherland {
        #[serde(rename = "As")]
        a_s: f64,
        #[serde(rename = "Ts")]
        t_s: f64,
    },
    #[serde(rename = "const")]
    Const { mu: f64 },
}

impl JsonCompressible {
    /// The gas, validated, with the `cp` check of §122.1 (`-permissive`
    /// warns and keeps the derived `c_p`).
    pub fn gas(&self) -> Result<crate::compressible::thermo::PerfectGas> {
        use crate::compressible::thermo::{PerfectGas, Viscosity};
        let g = PerfectGas {
            gamma: self.gamma,
            w: self.w,
            pr: self.pr.unwrap_or(crate::io::thermo_dict::PR_DEFAULT),
            pr_t: crate::io::thermo_dict::PR_T_DEFAULT,
            viscosity: match self.viscosity {
                JsonViscosity::Sutherland { a_s, t_s } => Viscosity::Sutherland { a_s, t_s },
                JsonViscosity::Const { mu } => Viscosity::Constant { mu },
            },
            p_op: self.p_operating,
        };
        g.validate()
            .map_err(|e| Error::Config(format!("physics.compressible: {e}")))?;
        if let Some(cp) = self.cp {
            if let Err(e) = g.check_stated_cp(cp) {
                if !crate::io::contract::permissive() {
                    return Err(e);
                }
                crate::io::contract::warn_once(
                    "physics.compressible.cp",
                    &format!("-permissive: {e}\n  using the derived c_p {}", g.cp()),
                );
            }
        }
        Ok(g)
    }
}

// ---- turbulence ------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum TurbulenceKind {
    #[serde(rename = "RAS")]
    Ras,
    #[serde(rename = "LES")]
    Les,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonWallFunctions {
    pub kappa: f64,
    #[serde(rename = "E")]
    pub e: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonTurbulence {
    pub kind: TurbulenceKind,
    /// `kEpsilon`, `kOmegaSST`, ... - validated at model-construction time,
    /// same as an OpenFOAM `momentumTransport`'s `RAS/model`; not here, so a
    /// build without a given model is not a reason to refuse every case.
    pub model: String,
    #[serde(rename = "wallFunctions")]
    pub wall_functions: JsonWallFunctions,
    /// SPEC-LIT §29.1 route (b): the case-level `wallTreatment` default every
    /// wall patch's four turbulence-closure types expand to, unless a patch's
    /// own `treatment` ([`JsonPatchRule::wall_treatment`]) or its own
    /// explicit `k`/`epsilon`/`omega`/`nut` overrides it. `standard` (the
    /// OpenFOAM-compatible default) when the case names none.
    #[serde(rename = "wallTreatment", default)]
    pub wall_treatment: WallTreatmentKind,
    /// SPEC-LIT §165.4: a model's coefficients by their dictionary names,
    /// lowered to where the dictionary route reads them; the keys per model
    /// are `models::registry::JSON_COEFF_KEYS` (kEpsilon's six since §134.8,
    /// and every RAS and LES model since T20-TRB-06b).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub coeffs: BTreeMap<String, f64>,
}

/// SPEC-LIT §29.1's four presets, as the JSONC format spells them -
/// `crate::io::case::WallTreatment`'s twin, kept separate so this module's
/// [`schemars`] derive is what puts the four names in [`emit_schema`]'s
/// output rather than a hand-written schema fragment that could drift from
/// the reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub enum WallTreatmentKind {
    Standard,
    Spalding,
    Rough,
    LowRe,
}

impl Default for WallTreatmentKind {
    fn default() -> Self {
        Self::Standard
    }
}

impl WallTreatmentKind {
    pub fn to_case(self) -> crate::io::case::WallTreatment {
        match self {
            Self::Standard => crate::io::case::WallTreatment::Standard,
            Self::Spalding => crate::io::case::WallTreatment::Spalding,
            Self::Rough => crate::io::case::WallTreatment::Rough,
            Self::LowRe => crate::io::case::WallTreatment::LowRe,
        }
    }
}

// ---- patches -----------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum PatchPresetKind {
    Wall,
    Inlet,
    Open,
    /// SPEC-LIT §34.1: `PatchKind::Empty` - the 2-D "this axis does not
    /// exist" declaration the solver has always understood
    /// (`OFPATCH_EMPTY`), newly nameable in JSONC. A CONSTRAINT, not a
    /// boundary condition: legal only on a slot exactly one cell across
    /// (checked in [`build_block`]), and a rule of this kind may not also
    /// carry a per-field BC (checked in [`validate_constraint_rules`]) -
    /// the constraint decides every field, and `field_setup::topology_override`
    /// would silently win over a per-field BC anyway, so naming one is
    /// always a mistake worth catching rather than a redundancy worth
    /// tolerating.
    Empty,
    /// SPEC-LIT §34.1: `PatchKind::Symmetry` - the mirror-plane constraint
    /// the solver's vector-reflection branch has always understood, newly
    /// nameable in JSONC. Same CONSTRAINT rules as [`Self::Empty`], minus
    /// the single-cell check (a symmetry plane has no such restriction).
    Symmetry,
    /// SPEC-LIT 119.3: `PatchKind::Wedge` - the third CONSTRAINT kind. Needs
    /// a mesh that has wedge sides (`mesh.wedge`, the 119.0 block): the
    /// reader refuses a `wedge` rule on a mesh without one, and on a wedge
    /// mesh holds `ymin`/`ymax` to a `wedge` rule and every other slot away
    /// from one. Same per-field refusal as [`Self::Empty`] and
    /// [`Self::Symmetry`] - the constraint decides every field,
    /// turbulence fields included - and 119.2's `BcKind::Wedge` is what the
    /// field seed and `field_setup::topology_override` force on its faces.
    Wedge,
    /// SPEC-LIT §122.6 and §126.6: the characteristic far field. Its rule
    /// states the free stream (`freestream`), and `U`, `p` and `T` all lower
    /// to `characteristicFarfield` at that state; only in a case with
    /// `physics.compressible`.
    Farfield,
    /// SPEC-LIT §122.6 and §126.2: supersonic inflow, `p`, `U` and `T` all
    /// `fixedValue` at the rule's `freestream`; only in a case with
    /// `physics.compressible`.
    #[serde(rename = "supersonicInlet")]
    SupersonicInlet,
}

/// A `farfield` or `supersonicInlet` rule's stated state (SPEC-LIT §122.6):
/// `p` is GAUGE, in the `p` field's datum (§122.2), `T` in kelvin.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonFreestream {
    #[serde(rename = "U")]
    pub u: [f64; 3],
    pub p: f64,
    #[serde(rename = "T")]
    pub t: f64,
}

/// One `{"type": "fixedValue", "value": ...}`-shaped scalar boundary
/// condition. Internally tagged, so `emit_schema` renders it as `oneOf` with
/// a `const` discriminator on `type` - deliverable 4 of this module.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", deny_unknown_fields)]
pub enum ScalarBc {
    #[serde(rename = "fixedValue")]
    FixedValue { value: f64 },
    #[serde(rename = "inletOutlet")]
    InletOutlet {
        #[serde(rename = "inletValue")]
        inlet_value: f64,
    },
    #[serde(rename = "zeroGradient")]
    ZeroGradient {},
    /// SPEC-LIT §29.3's Jayatilleke thermal wall function, nameable
    /// explicitly on `T` with its own wall target temperature `T_w` -
    /// [`TurbBc`]'s wall-function variants already carry a `value` this same
    /// way for `nut`/`k`/`epsilon`/`omega`; `T` had no such variant, only the
    /// case-level `wallTreatment` auto-completion of [`t_spec_for`], which
    /// (deliberately, until this variant existed) never has a wall
    /// temperature of its own to write and falls back to the neighbour
    /// cell's value - fine for an adiabatic-ish plume floor, useless for a
    /// genuinely hot wall against a cooler bulk (SPEC-LIT §29.3's own
    /// deferred gate: a channel with fixed-T hot walls). An explicit
    /// `T: { "type": "thermalWallFunction", "value": T_w }` on a wall rule is
    /// the highest-precedence route of §29.1's table and is honoured here the
    /// same way an explicit `nutkWallFunction { value }` already is.
    #[serde(rename = "thermalWallFunction")]
    ThermalWallFunction { value: f64 },
    /// SPEC-LIT §32.2's redesigned thermal-wall gate: a wall carrying a fixed
    /// heat FLUX `q` (W/m^2) rather than a temperature -
    /// `crate::field::BcKind::FixedFluxTemperature`. Deliberately the SAME
    /// JSON type on a `wallTreatment: standard` wall-function mesh and a
    /// `lowRe` resolved one - see that `BcKind` variant's own doc for why one
    /// condition is exact on both.
    #[serde(rename = "fixedFluxTemperature")]
    FixedFluxTemperature { q: f64 },
    /// SPEC-LIT §120.1's `fixedProfile`: a Function1 `table` of the face
    /// coordinate `s = (d/|d|).x_f - origin` (`d` the `direction`, `origin`
    /// 0 by default, `x_f` the face centre), evaluated once at setup - so a
    /// radial profile (the Sandia Flame D inlet, SPEC-LIT §134.8) is one
    /// condition on ONE zmin patch where three zmin patches cannot exist
    /// (SPEC-LIT §119.3). It lowers to the same `direction`/`origin`/
    /// `profile` entries the dictionary route reads
    /// (`crate::function1::patch_entries`); fewer than two points, an `s`
    /// not strictly increasing, a zero or non-finite direction and a
    /// non-finite value are refused by name at lowering.
    #[serde(rename = "fixedProfile")]
    FixedProfile {
        direction: [f64; 3],
        #[serde(default)]
        origin: f64,
        profile: Vec<[f64; 2]>,
    },
}

/// Vector counterpart of [`ScalarBc`], for `U`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", deny_unknown_fields)]
pub enum VectorBc {
    #[serde(rename = "fixedValue")]
    FixedValue { value: [f64; 3] },
    #[serde(rename = "inletOutlet")]
    InletOutlet {
        #[serde(rename = "inletValue")]
        inlet_value: [f64; 3],
    },
    #[serde(rename = "zeroGradient")]
    ZeroGradient {},
    /// The vector twin of [`ScalarBc::FixedProfile`] - SPEC-LIT §120.1's
    /// `fixedProfile`; in JSON one point is `[s, [ux, uy, uz]]`.
    #[serde(rename = "fixedProfile")]
    FixedProfile {
        direction: [f64; 3],
        #[serde(default)]
        origin: f64,
        profile: Vec<(f64, [f64; 3])>,
    },
}

/// One `k`/`epsilon`/`omega`/`nut` boundary condition. A superset of
/// [`ScalarBc`]: a turbulence closure field's wall treatment is a wall
/// FUNCTION, not `fixedValue`/`zeroGradient`, and which one governs whether
/// [`crate::field_setup::WallFaces::from_case`] treats a patch as a wall at
/// all (it reads `epsilon`'s and `nut`'s own patch *type strings* - see that
/// function and `crate::field_setup::wall_cell_faces`/`nut_wall_faces`). This
/// type exists because the B3 gate (`docs/05-io-redesign.md` phase 1) needs a
/// JSONC case to reproduce a generated OpenFOAM case's `k`/`epsilon`/`nut`
/// EXACTLY, wall-function type strings included - `JsonPatchTurbulence`'s
/// intensity/mixing-length inlet estimate has nothing to say about a wall
/// patch's type, only an inlet's value. `value` is the uniform value written
/// on every variant, including the wall-function ones: OpenFOAM itself writes
/// a `value` entry there too (the field's own initial guess before the wall
/// function first runs), and `docs/case-example.json`'s own generated
/// counterpart does the same - see e.g. `cases/plumeB/0/k`'s `floor` entry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", deny_unknown_fields)]
pub enum TurbBc {
    #[serde(rename = "fixedValue")]
    FixedValue { value: f64 },
    #[serde(rename = "zeroGradient")]
    ZeroGradient {},
    /// `nut`'s own non-wall-function type (an inlet/outlet with no
    /// prescribed eddy viscosity) - OpenFOAM's `calculated`.
    #[serde(rename = "calculated")]
    Calculated { value: f64 },
    #[serde(rename = "kqRWallFunction")]
    KqRWallFunction { value: f64 },
    #[serde(rename = "epsilonWallFunction")]
    EpsilonWallFunction { value: f64 },
    #[serde(rename = "omegaWallFunction")]
    OmegaWallFunction { value: f64 },
    #[serde(rename = "nutkWallFunction")]
    NutkWallFunction { value: f64 },
    /// SPEC-LIT §15.1/§29.1: `y+` from the local velocity rather than `k` -
    /// an explicit per-patch override of the `spalding` preset row's `nut`,
    /// nameable on its own patch under any case-level default (§29.1's
    /// precedence: "explicit per-field BCs...override").
    #[serde(rename = "nutUWallFunction")]
    NutUWallFunction { value: f64 },
    /// SPEC-LIT §15.2/§29.1: `nu_t,w = 0`, no wall model - the `lowRe`
    /// preset row's `nut`, nameable explicitly on one patch.
    #[serde(rename = "nutLowReWallFunction")]
    NutLowReWallFunction { value: f64 },
    /// SPEC-LIT §15.4/§29.1: the resolved-sublayer `k` completion - the
    /// `lowRe` preset row's `k`, nameable explicitly on one patch.
    #[serde(rename = "kLowReWallFunction")]
    KLowReWallFunction { value: f64 },
    /// SPEC-LIT §30.1: the LES wall model, nameable on one patch - what the `standard`/`spalding` rows lower to under LES.
    /// Refused under a RAS model (SPEC-LIT §162.7, R-W1).
    #[serde(rename = "wernerWengleWallFunction")]
    WernerWengleWallFunction { value: f64 },
}

/// The turbulence intensity/mixing-length estimate an inlet carries, in the
/// same units OpenFOAM's own `turbulentIntensityKineticEnergyInlet` /
/// `turbulentMixingLengthDissipationRateInlet` take: `intensity` a fraction
/// of the inlet speed, `mixingLength` an absolute length in metres (NOT a
/// fraction - `crate::blockgen`'s canned cases multiply a fraction by a
/// hydraulic diameter internally; a case file names the length directly).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct JsonPatchTurbulence {
    pub intensity: f64,
    pub mixing_length: f64,
}

/// One ordered rule of the `patches` array.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonPatchRule {
    #[serde(rename = "match")]
    pub pattern: String,
    pub kind: PatchPresetKind,
    #[serde(rename = "U", default, skip_serializing_if = "Option::is_none")]
    pub u: Option<VectorBc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p: Option<ScalarBc>,
    /// `T`'s own condition. A `wall` without one takes its wall treatment's `thermalWallFunction`, which in a
    /// laminar run holds it at the temperature it starts with; an insulated wall states `zeroGradient`.
    #[serde(rename = "T", default, skip_serializing_if = "Option::is_none")]
    pub t: Option<ScalarBc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turbulence: Option<JsonPatchTurbulence>,
    /// `k`'s own condition. Only required when `initial.k` is given (this
    /// case solves `k`) - see [`turb_field_spec`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k: Option<TurbBc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epsilon: Option<TurbBc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub omega: Option<TurbBc>,
    /// `nut`'s own condition. A wall rule without one takes its `treatment`'s row: SPEC-LIT §29.1's under RAS,
    /// §30.1's under LES (`standard`/`spalding` -> `wernerWengleWallFunction`, `lowRe` -> `nutLowReWallFunction`,
    /// `rough` refused) - SPEC-LIT §162.7.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nut: Option<TurbBc>,
    /// `nuTilda`'s own condition (SPEC-LIT 58.1); a wall rule without one takes `fixedValue 0`.
    #[serde(rename = "nuTilda", default, skip_serializing_if = "Option::is_none")]
    pub nu_tilda: Option<TurbBc>,
    /// `gamma`'s own condition (SPEC-LIT 89.1, 91.1); a wall rule without one takes `zeroGradient`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gamma: Option<TurbBc>,
    /// `ReThetat`'s own condition (SPEC-LIT 89.1); a wall rule without one takes `zeroGradient`.
    #[serde(rename = "ReThetat", default, skip_serializing_if = "Option::is_none")]
    pub re_thetat: Option<TurbBc>,
    /// SPEC-LIT §29.1 route (b): this patch's own `wallTreatment` override,
    /// on a `wall`-kind patch only - `None` falls back to
    /// `turbulence.wallTreatment`, the case-level default. Meaningless (and
    /// simply unused) on an `inlet`/`open` rule.
    #[serde(rename = "treatment", default, skip_serializing_if = "Option::is_none")]
    pub wall_treatment: Option<WallTreatmentKind>,
    /// Sand-grain height, m - required when the effective treatment (this
    /// rule's own [`Self::wall_treatment`], or the case default) is `rough`.
    #[serde(rename = "Ks", default, skip_serializing_if = "Option::is_none")]
    pub ks: Option<f64>,
    /// The roughness constant; defaults to `0.5` (SPEC-LIT §15.3's "uniform
    /// sand") when `Ks` is given and this is not.
    #[serde(rename = "Cs", default, skip_serializing_if = "Option::is_none")]
    pub cs: Option<f64>,
    /// SPEC-LIT §122.6: the state a `farfield` or `supersonicInlet` rule
    /// states, required there and refused on every other kind.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freestream: Option<JsonFreestream>,
    /// SPEC-LIT §20.12: phase 1's volume fraction, in a case with a `vof`
    /// block only. Absent, a wall takes `zeroGradient` and an `open` rule
    /// `inletOutlet` at 0; an `inlet` rule must state it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<ScalarBc>,
}

// ---- initial -----------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonInitial {
    #[serde(rename = "U")]
    pub u: [f64; 3],
    /// Absent for an isothermal case - not every case solves a temperature
    /// equation, and a `0` here would claim one does.
    #[serde(rename = "T", default, skip_serializing_if = "Option::is_none")]
    pub t: Option<f64>,
    pub p: f64,
    /// The seven turbulence closure fields (`k`, `epsilon`, `omega`, `nut`,
    /// `nuTilda`, `gamma`, `ReThetat`), each absent when the case does
    /// not solve it - same reasoning as [`Self::t`]. Present exactly when a
    /// `patches[]` rule must carry the matching [`TurbBc`] - see
    /// [`turb_field_spec`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epsilon: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub omega: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nut: Option<f64>,
    /// Spalart-Allmaras's working variable nu~, m2/s (SPEC-LIT 58.1); 3 nu to 5 nu in a free stream.
    #[serde(rename = "nuTilda", default, skip_serializing_if = "Option::is_none")]
    pub nu_tilda: Option<f64>,
    /// The transition models' intermittency (SPEC-LIT 89.1, 91.1); 1 in a free stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gamma: Option<f64>,
    /// kOmegaSSTLM's transported Re_theta_t (SPEC-LIT 89.1); from the free stream's Tu (89.2).
    #[serde(rename = "ReThetat", default, skip_serializing_if = "Option::is_none")]
    pub re_thetat: Option<f64>,
    /// Phase 1's volume fraction, in [0, 1] (SPEC-LIT 20.12): required with a
    /// `vof` block and refused without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    /// SPEC-LIT 125.8.1: `initial.regions`, the boxes that override `U`, `p`,
    /// `T` and/or `alpha` in the cells whose centre lies in them.
    /// `ofgpu-compressible` applies them (`physics.compressible`),
    /// `ofgpu-lowmach` on a case with a `dust.cloud`, `ofgpu-vof` on one with
    /// a `vof` block; [`JsonCase::lower`] refuses them on any other case.
    /// Absent means uniform.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regions: Vec<JsonInitialRegion>,
}

/// One `initial.regions` entry (SPEC-LIT 125.8.1): a box of cell centres,
/// each stated field overriding the uniform `initial` value in the cells
/// whose centre falls inside it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonInitialRegion {
    /// The cell-centre box, in mesh coordinates, closed on both ends.
    #[serde(rename = "box")]
    pub bounds: JsonBounds,
    /// The velocity the region's cells take, absent keeps `initial.U`.
    #[serde(rename = "U", default, skip_serializing_if = "Option::is_none")]
    pub u: Option<[f64; 3]>,
    /// The gauge pressure the region's cells take, absent keeps `initial.p`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p: Option<f64>,
    /// The temperature the region's cells take, absent keeps `initial.T`.
    /// Requires `initial.T` on the case - the gas law has no state without
    /// one to override.
    #[serde(rename = "T", default, skip_serializing_if = "Option::is_none")]
    pub t: Option<f64>,
    /// Phase 1's volume fraction in the region's cells, in [0, 1]
    /// (SPEC-LIT 20.12); absent keeps `initial.alpha`. Needs a `vof` block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
}

// ---- numerics ------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum AlgorithmKind {
    #[serde(rename = "SIMPLE")]
    Simple,
    #[serde(rename = "PISO")]
    Piso,
    #[serde(rename = "PIMPLE")]
    Pimple,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonAlgorithm {
    pub kind: AlgorithmKind,
    #[serde(rename = "outerCorrectors", default, skip_serializing_if = "Option::is_none")]
    pub outer_correctors: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correctors: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonLaplacian {
    /// The `snGradSchemes` half of a `laplacianSchemes` entry -
    /// `crate::io::schemes::parse_sn_grad`'s grammar (`corrected`,
    /// `uncorrected`, `limited <alpha>`). The `Gauss <interpolation>` half is
    /// not exposed: `linear` is the only interpolation this solver has, so
    /// there is nothing for a case to choose.
    #[serde(rename = "snGrad")]
    pub sn_grad: String,
    #[serde(rename = "nonOrthogonalCorrectors")]
    pub non_orthogonal_correctors: usize,
}

/// One `numerics.solvers` rule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonSolverRule {
    #[serde(rename = "match")]
    pub pattern: String,
    pub solver: String,
    /// `none`, `diagonal`, `DIC`, `DILU`; `GAMG` on the pressure (SPEC-LIT
    /// 141.7); `cartesianMG` on `p_rgh` of `ofgpu-vof` with solver `PCG`, and on
    /// `p` and P1's `G` with solver `PCG` or `PBiCGStab`, on a mesh that is a
    /// full box of cells (SPEC-LIT 20.18).
    pub preconditioner: String,
    pub tolerance: f64,
    /// `SolverControls::default`'s own `0.0` (no relative tolerance) when
    /// absent - the same fallback an OpenFOAM `solvers/<var>` entry with no
    /// `relTol` gets from `read_solver_controls`.
    #[serde(rename = "relTol", default)]
    pub rel_tol: f64,
    /// `SolverControls::default`'s own `1000` when absent, for the same
    /// reason as [`Self::rel_tol`].
    #[serde(rename = "maxIter", default = "default_max_iter")]
    pub max_iter: Label,
    /// The GAMG settings of SPEC-LIT 141.7, allowed only on a rule whose
    /// `solver` or `preconditioner` is `GAMG`. Absent: the cycle's
    /// defaults (SPEC-LIT 141.5) and `cacheAgglomeration` true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gamg: Option<JsonGamg>,
}

fn default_max_iter() -> Label {
    SolverControls::default().max_iter
}

/// A rule's `gamg` block (SPEC-LIT 141.7): the keys of an OpenFOAM GAMG
/// entry this solver honours, each optional. OpenFOAM's `mergeLevels` and
/// `agglomerator` are not keys here; `deny_unknown_fields` refuses them by
/// name with the accepted keys as the menu.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonGamg {
    /// `Chebyshev` (default), `l1Jacobi` or `Jacobi` (weighted, 2/3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smoother: Option<String>,
    /// Pre-smoothing sweeps (default 2).
    #[serde(rename = "nPreSweeps", default, skip_serializing_if = "Option::is_none")]
    pub n_pre_sweeps: Option<usize>,
    /// Post-smoothing sweeps (default 2).
    #[serde(rename = "nPostSweeps", default, skip_serializing_if = "Option::is_none")]
    pub n_post_sweeps: Option<usize>,
    /// Coarsening stops at or below this many cells (default 64, at least 1).
    #[serde(rename = "nCellsInCoarsestLevel", default, skip_serializing_if = "Option::is_none")]
    pub n_cells_in_coarsest_level: Option<usize>,
    /// The most levels, the finest counted (default 50, at least 1).
    #[serde(rename = "maxLevels", default, skip_serializing_if = "Option::is_none")]
    pub max_levels: Option<usize>,
    /// Keep the hierarchy while the matrix is unchanged (default true).
    #[serde(rename = "cacheAgglomeration", default, skip_serializing_if = "Option::is_none")]
    pub cache_agglomeration: Option<bool>,
}

impl JsonGamg {
    /// Lower onto [`crate::io::case::GamgControls`], refusing what
    /// `read_gamg_controls` refuses, named under `p`.
    fn lower(&self, p: &str) -> Result<crate::io::case::GamgControls> {
        let mut g = crate::io::case::GamgControls::default();
        if let Some(s) = &self.smoother {
            g.cycle.hierarchy.smoother =
                crate::io::case::gamg_smoother_from_name(&format!("{p}smoother"), s)?;
        }
        if let Some(v) = self.n_pre_sweeps {
            g.cycle.n_pre = v;
        }
        if let Some(v) = self.n_post_sweeps {
            g.cycle.n_post = v;
        }
        crate::io::case::check_gamg_sweeps(&g, p)?;
        for (key, v, slot) in [
            ("nCellsInCoarsestLevel", self.n_cells_in_coarsest_level, &mut g.cycle.hierarchy.n_cells_coarsest),
            ("maxLevels", self.max_levels, &mut g.cycle.hierarchy.max_levels),
        ] {
            if let Some(v) = v {
                if v == 0 {
                    return Err(Error::Config(format!(
                        "{p}{key} is 0: it must be a whole number of at least 1 (SPEC-LIT 141.7)"
                    )));
                }
                *slot = v;
            }
        }
        if let Some(c) = self.cache_agglomeration {
            g.cache_agglomeration = c;
        }
        Ok(g)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonNumerics {
    pub algorithm: JsonAlgorithm,
    /// `ddtSchemes/default`'s grammar - `crate::timescheme::DdtScheme::parse`.
    pub ddt: String,
    /// `divSchemes`, keyed by entry name (`"default"`, `"div(phi,U)"`, ...).
    /// A map rather than named fields: the set of equations a case names here
    /// is open-ended, and `crate::io::schemes::parse_div` is what validates
    /// each value, not this type.
    pub div: BTreeMap<String, String>,
    /// `gradSchemes/default` - `crate::io::schemes::parse_grad`'s grammar.
    pub grad: String,
    pub laplacian: JsonLaplacian,
    /// `relaxationFactors/equations`, keyed by field name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub relaxation: BTreeMap<String, f64>,
    /// ORDERED, matched first-to-last against the equation's name - the same
    /// reason `patches` is an array rather than a map.
    pub solvers: Vec<JsonSolverRule>,
}

// ---- run -----------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonRun {
    /// The end time the case asks for. Honoured: both case readers turn it
    /// into `TurbulenceControls::n_outer_iterations` (steady) or a step count
    /// (transient). `ofgpu-lowmach` takes its run MODE from `-endTime`/`-deltaT`
    /// instead and prints which of the two is in force (SPEC-LIT S13.4.2).
    #[serde(rename = "endTime")]
    pub end_time: f64,
    /// The time step. Honoured; `-deltaT` on the command line overrides it.
    #[serde(rename = "deltaT")]
    pub delta_t: f64,
    /// `false` (the default) is a fixed step, which every driver honours.
    ///
    /// `true` is honoured by `ofgpu-vof` alone (SPEC-LIT 20.12), the one
    /// adaptive loop in this crate, which reads `adjustTimeStep`, `maxCo` and
    /// `maxDeltaT` here. Any other driver answers with a SPEC-LIT S13.4 ERROR
    /// naming the alternatives; `-permissive` there substitutes a fixed step
    /// of `deltaT` and says so.
    #[serde(rename = "adjustTimeStep", default)]
    pub adjust_time_step: bool,
    /// The Courant ceiling an adaptive step holds. A SPEC-LIT S13.4 ERROR in
    /// every driver but `ofgpu-vof`, for the same reason as
    /// `adjustTimeStep`: it only means anything to a loop that adjusts its
    /// step.
    #[serde(rename = "maxCo", default, skip_serializing_if = "Option::is_none")]
    pub max_co: Option<f64>,
    /// The largest `deltaT` an adaptive step may rise to, s (SPEC-LIT 20.12):
    /// `ofgpu-vof` only, refused elsewhere as `maxCo` is. Absent is no
    /// ceiling.
    #[serde(rename = "maxDeltaT", default, skip_serializing_if = "Option::is_none")]
    pub max_delta_t: Option<f64>,
}

// ---- output ----------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// The dense voxel grid a renderer reads - SPEC-LIT S44.1.
///
/// Resolved by [`crate::io::output_plan::OutputPlan::from_json`], which is
/// where every S13.4 refusal about these six entries lives; nothing here
/// validates, exactly as nothing else in this file does.
pub struct JsonVisualisation {
    /// `vdb`, `nvdb`, or a comma list of them. A format from `exact`'s
    /// column (`vtu`, `openfoam`) is an error naming `exact`; `usda` is an
    /// error naming `usdScene`.
    pub format: String,
    /// Seconds of physical time between writes. Absent (or `0`) is
    /// "the final state, once" - SPEC-LIT S44.4. Was REQUIRED before S44.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval: Option<f64>,
    /// Which cell fields to write, and in what order. Absent is every field
    /// the run has - SPEC-LIT S44.2.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fields: Option<Vec<String>>,
    /// `fp32` (the default) or `fp16` - SPEC-LIT S44.3. This is the ONE
    /// place in the case format where reduced precision is legitimate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision: Option<String>,
    /// Also write a `.usda` scene referencing the volume files.
    #[serde(rename = "usdScene", default)]
    pub usd_scene: bool,
    /// The lattice a mesh that is not a uniform Cartesian box is sampled
    /// onto - SPEC-LIT 117.3. Absent is every default of that table. A
    /// uniform Cartesian box is written on its own cells and never reads it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lattice: Option<JsonLattice>,
    /// The Isaac Sim profile - SPEC-LIT 117.9: one `density` grid on the
    /// `.vdb` and the `.usda` scene. Absent writes exactly what this crate
    /// has always written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub isaac: Option<JsonIsaac>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// `output.visualisation.isaac` - SPEC-LIT 117.9's nine keys, `field`
/// required, the rest optional. Resolved, and every 117.12 refusal raised,
/// by [`crate::io::output_plan::OutputPlan::from_json`]; nothing here
/// validates.
pub struct JsonIsaac {
    /// `index` (the default) or `pathtrace` - 117.9's two profiles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    /// The cell field the density is made from. Required.
    pub field: String,
    /// `opticalDepth` (the default) or `physical` - 117.9's two scalings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scaling: Option<String>,
    /// The target optical depth of the densest column (`opticalDepth`);
    /// absent is 2.0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tau: Option<f64>,
    /// `[f_lo, f_hi]` of the normalisation (`opticalDepth`); absent is the
    /// min and max of the field over the fluid voxels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<[f64; 2]>,
    /// Specific extinction, m^2/kg (`physical`); absent is 8700 - 117.14's
    /// 8.7 m^2/g of Mulholland & Croarkin 2000.
    #[serde(rename = "Km", default, skip_serializing_if = "Option::is_none")]
    pub km: Option<f64>,
    /// `density` (the default) or `massFraction` - what `rho_s` is (117.14).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// The stage's up axis; absent is `"Z"`.
    #[serde(rename = "upAxis", default, skip_serializing_if = "Option::is_none")]
    pub up_axis: Option<String>,
    /// The stage's unit scale; absent is 1.0.
    #[serde(rename = "metersPerUnit", default, skip_serializing_if = "Option::is_none")]
    pub meters_per_unit: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// `output.visualisation.lattice` - SPEC-LIT 117.3's six keys, every one
/// optional. Resolved, and every 117.12 refusal raised, by
/// [`crate::io::output_plan::OutputPlan::from_json`]; nothing here
/// validates.
pub struct JsonLattice {
    /// The voxel edge `h`, in metres; voxels are cubes. Absent is
    /// `(min_c V_c)^(1/3)`, the cube root of the smallest cell volume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voxel: Option<f64>,
    /// `[xlo, ylo, zlo, xhi, yhi, zhi]`, metres. Absent is the bounding box
    /// of the mesh points.
    #[serde(rename = "box", default, skip_serializing_if = "Option::is_none")]
    pub bbox: Option<[f64; 6]>,
    /// The voxel budget; absent is 8 000 000. An explicit `voxel` the
    /// budget would coarsen more than 16 times is refused (117.3).
    #[serde(rename = "maxVoxels", default, skip_serializing_if = "Option::is_none")]
    pub max_voxels: Option<usize>,
    /// `cell` (the default) or `linear` - SPEC-LIT 117.5.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample: Option<String>,
    /// `dense` (the default) or `fluid` - SPEC-LIT 117.6.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activation: Option<String>,
    /// The value of a voxel no cell claims; absent is `0.0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// Interchange with the polyhedra preserved - SPEC-LIT S44.1.
pub struct JsonExact {
    /// `vtu` or `openfoam` (`foam`), or a comma list. A volume format is an
    /// error naming `visualisation`.
    pub format: String,
    /// Seconds of physical time between writes; absent is "once, at the
    /// end" - SPEC-LIT S44.4.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval: Option<f64>,
    /// **Always a SPEC-LIT S44.3 error.** Present as a field, rather than
    /// left to `deny_unknown_fields`, so the message can say *why* - a lossy
    /// "exact" format is a contradiction in the name - and name
    /// `visualisation.precision`, where reduced precision belongs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// This solver's own state, to resume from - SPEC-LIT S44.1/S44.5.
pub struct JsonRestart {
    /// Seconds of physical time between checkpoints; absent is "once, at
    /// the end".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval: Option<f64>,
    /// How many checkpoints to retain. `0` keeps every one of them -
    /// SPEC-LIT S44.5, and the safe reading of a zero is the one that
    /// deletes nothing.
    pub keep: usize,
    /// **Always a SPEC-LIT S44.3 error**, for a sharper reason than
    /// `exact`'s: S5.1's argument for carrying `phi` in a checkpoint is that
    /// a re-derived flux is not the conservative one, and a rounded one is
    /// not either.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// One point whose fields are written every step - SPEC-LIT §166.2.
pub struct JsonOutputProbe {
    /// Letters, digits and `_`; it names the columns of `probes.csv`.
    pub name: String,
    /// `[x, y, z]`, m, in the case's coordinates.
    pub point: Vec<f64>,
    /// Names of fields the run solves, `U` among them.
    pub fields: Vec<String>,
    /// Steps between rows; absent is 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// The force and moment of the fluid on named patches - SPEC-LIT §166.3.
pub struct JsonOutputForce {
    /// Letters, digits and `_`; it names the columns of `forces.csv`.
    pub name: String,
    pub patches: Vec<String>,
    /// The point the moment is taken about, `[x, y, z]`, m; `centre` is read
    /// as the same key.
    #[serde(alias = "centre")]
    pub about: Vec<f64>,
    /// `full` (default) or `solved`: the whole pressure, or the solver's own
    /// variable without its hydrostatic part.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressure: Option<String>,
    /// Steps between rows; absent is 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<JsonForceReference>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// What `Cd`, `Cl` and `Cm` are made with - SPEC-LIT §166.3.
pub struct JsonForceReference {
    /// m/s
    #[serde(rename = "U")]
    pub u: f64,
    /// m^2
    pub area: f64,
    /// m
    pub length: f64,
    /// kg/m^3; not read where the force is per density.
    pub rho: f64,
    pub drag: Vec<f64>,
    pub lift: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// The mean in time, and the resolved variance - SPEC-LIT §166.6.
pub struct JsonOutputAverage {
    /// The time the average starts, s; absent is 0.
    #[serde(default)]
    pub from: f64,
    pub fields: Vec<String>,
    /// Also the variance of each field, and of `U` its six resolved stresses.
    #[serde(default)]
    pub variance: bool,
}

/// What `-monitor FILE` holds: the three keys of SPEC-LIT §166.1, for a case
/// that is written as dictionaries.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonMonitor {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probes: Option<Vec<JsonOutputProbe>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forces: Option<Vec<JsonOutputForce>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub average: Option<JsonOutputAverage>,
}

/// What this run writes: three sub-blocks, three purposes - SPEC-LIT S44 -
/// and the three keys of S166, off unless named.
///
/// This block was a S13.4 refusal in its entirety until S44, and the reason
/// is worth keeping: three of its knobs (`visualisation.fields`,
/// `visualisation.precision`, `restart.keep`) had no implementation anywhere
/// in the crate, so honouring `format` and `interval` because they happened
/// to exist and dropping the other three in silence would have manufactured
/// S13.4.1's own defect inside its fix. S44 builds all three
/// ([`crate::io::output_plan::FieldSelection`],
/// [`crate::io::nvdb::Precision`] on both volume writers, and
/// [`crate::restart::Checkpoints`]) and then honours the block whole.
///
/// Resolution, and every S13.4 refusal, is
/// [`crate::io::output_plan::OutputPlan::from_json`]. A case that carries
/// this block must NOT also name `-output`/`-writeInterval`/`-restartWrite`
/// on the command line: those are the same settings said twice, and naming
/// both is an error rather than a silent winner (S44.6).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonOutput {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visualisation: Option<JsonVisualisation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact: Option<JsonExact>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restart: Option<JsonRestart>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probes: Option<Vec<JsonOutputProbe>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forces: Option<Vec<JsonOutputForce>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub average: Option<JsonOutputAverage>,
}

impl JsonOutput {
    /// Whether the block says what whole fields or checkpoints to write: any
    /// block that is not S166's keys alone.
    pub fn writes_fields(&self) -> bool {
        self.visualisation.is_some()
            || self.exact.is_some()
            || self.restart.is_some()
            || self.monitor_key().is_none()
    }

    /// The first of S166's keys this block names, for a program that has no
    /// monitor and refuses it by name.
    pub fn monitor_key(&self) -> Option<&'static str> {
        if self.probes.is_some() {
            Some("probes")
        } else if self.forces.is_some() {
            Some("forces")
        } else if self.average.is_some() {
            Some("average")
        } else {
            None
        }
    }
}

// ==========================================================================
//  2. Reading: strip JSONC, deserialise with a JSON-path error
// ==========================================================================

/// The dialect this reader accepts: JSON plus `//`/`/* */` comments plus
/// trailing commas, and nothing else - `docs/05-io-redesign.md` section 4.1's
/// own words for the decision. `jsonc_parser`'s defaults are far looser
/// (single-quoted strings, hex numbers, unary `+`, missing commas), so every
/// other relaxation is turned off explicitly rather than inherited.
fn parse_options() -> jsonc_parser::ParseOptions {
    jsonc_parser::ParseOptions {
        allow_comments: true,
        allow_trailing_commas: true,
        allow_loose_object_property_names: false,
        allow_missing_commas: false,
        allow_single_quoted_strings: false,
        allow_hexadecimal_numbers: false,
        allow_unary_plus_numbers: false,
    }
}

/// A JSONC number is kept as source text (`"1.5e-5"`, `"98"`, `"-1"`); this is
/// what makes an integer literal deserialise into a `u32`/`usize` field and a
/// decimal literal deserialise into an `f64` one - `serde_json::Number`
/// distinguishes the two internally and a `Number` built only through
/// `from_f64` can never satisfy `as_u64`/`as_i64` again, whatever the value.
/// Losing that distinction here would make `"cells": [98, 42, 20]` fail to
/// parse into `[u32; 3]`.
fn number_from_raw(raw: &str) -> Result<serde_json::Number> {
    if !raw.contains(['.', 'e', 'E']) {
        if let Ok(i) = raw.parse::<i64>() {
            return Ok(serde_json::Number::from(i));
        }
        if let Ok(u) = raw.parse::<u64>() {
            return Ok(serde_json::Number::from(u));
        }
    }
    let f: f64 = raw
        .parse()
        .map_err(|_| Error::Config(format!("\"{raw}\" is not a number")))?;
    serde_json::Number::from_f64(f)
        .ok_or_else(|| Error::Config(format!("\"{raw}\" is not a finite number")))
}

/// [`jsonc_parser::JsonValue`] -> [`serde_json::Value`], so the rest of the
/// pipeline (deserialisation, the JSON-path error reporter) can be the
/// ordinary `serde_json`/`serde_path_to_error` combination and does not have
/// to know a JSONC-specific value type exists.
fn jsonc_to_serde(v: jsonc_parser::JsonValue) -> Result<serde_json::Value> {
    Ok(match v {
        jsonc_parser::JsonValue::Null => serde_json::Value::Null,
        jsonc_parser::JsonValue::Boolean(b) => serde_json::Value::Bool(b),
        jsonc_parser::JsonValue::String(s) => serde_json::Value::String(s.into_owned()),
        jsonc_parser::JsonValue::Number(raw) => serde_json::Value::Number(number_from_raw(raw)?),
        jsonc_parser::JsonValue::Array(arr) => {
            let mut out = Vec::new();
            for item in arr {
                out.push(jsonc_to_serde(item)?);
            }
            serde_json::Value::Array(out)
        }
        jsonc_parser::JsonValue::Object(obj) => {
            let mut map = serde_json::Map::new();
            for (k, val) in obj {
                map.insert(k.into_owned(), jsonc_to_serde(val)?);
            }
            serde_json::Value::Object(map)
        }
    })
}

/// Read and parse a `.jsonc` case file into the typed tree.
///
/// Unknown fields and unknown enum variants (an unrecognised `patches[].kind`,
/// a BC `type` this format does not define, ...) are the `#[serde(deny_unknown_fields)]`
/// and internally-tagged-enum machinery's own errors, which already name what
/// exists - the `SPEC-LIT` §13.4 diagnostic this reader owes a case with a
/// typo in it. [`serde_path_to_error`] adds the piece `serde` alone does not
/// give: WHERE in the file, as a JSON path (`patches[3].kind`), rather than
/// just what.
pub fn read_case_jsonc(path: &Path) -> Result<JsonCase> {
    let text = std::fs::read_to_string(path).path(path)?;
    let mut case = read_case_jsonc_str(&text, &path.display().to_string())?;
    // SPEC-LIT §158.10: a relative `mesh.path` resolves against the file's
    // own directory.
    case.base_dir = path.parent().map(Path::to_path_buf);
    Ok(case)
}

/// [`read_case_jsonc`] on text already in memory - what a test that writes
/// two cases differing in one byte needs.
pub fn read_case_jsonc_str(text: &str, what: &str) -> Result<JsonCase> {
    let mut value = jsonc_value(text, what)?;
    // SPEC-LIT 20.20: a named fluid's numbers, where the case states none.
    let named = crate::vof_fluid::write_numbers(&mut value)?;
    let mut case: JsonCase = deserialize_value(value, what)?;
    if let Some(vof) = &mut case.vof {
        vof.named = named;
    }
    Ok(case)
}

/// Parse any JSONC document into any `serde` type, with the same comment and
/// trailing-comma handling, the same number-literal rules and the same
/// `serde_path_to_error` diagnostics [`read_case_jsonc`] gets.
///
/// Exists so a SECOND case format (SPEC-LIT §47.4's multi-region conduction
/// case, `crate::io::case_cht`) reads exactly the way this one does rather
/// than growing a second parser with its own quirks. `deny_unknown_fields` on
/// the target type is what turns a mistyped entry into an error instead of a
/// silently ignored one, and both formats set it.
pub fn parse_jsonc_file<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let text = std::fs::read_to_string(path).path(path)?;
    parse_jsonc_str(&text, &path.display().to_string())
}

/// [`parse_jsonc_file`] on text already in memory - what a test that writes
/// two cases differing in one byte needs.
pub fn parse_jsonc_str<T: serde::de::DeserializeOwned>(text: &str, what: &str) -> Result<T> {
    deserialize_value(jsonc_value(text, what)?, what)
}

/// The JSONC document as a [`serde_json::Value`], before any type has had an
/// opinion about it.
fn jsonc_value(text: &str, what: &str) -> Result<serde_json::Value> {
    let parsed = jsonc_parser::parse_to_value(text, &parse_options())
        .map_err(|e| Error::Parse { path: what.to_string(), msg: e.to_string() })?;
    let Some(value) = parsed else {
        return Err(Error::Parse {
            path: what.to_string(),
            msg: "empty JSONC document".to_string(),
        });
    };
    jsonc_to_serde(value)
}

/// [`jsonc_value`]'s output, deserialised, with `serde_path_to_error`'s JSON
/// path in the message - WHERE in the file, and not just what.
fn deserialize_value<T: serde::de::DeserializeOwned>(
    value: serde_json::Value,
    what: &str,
) -> Result<T> {
    serde_path_to_error::deserialize(value).map_err(|e| {
        let json_path = e.path().to_string();
        Error::Parse {
            path: what.to_string(),
            msg: format!("{json_path}: {}", e.into_inner()),
        }
    })
}

// ==========================================================================
//  3. Lowering: the JSON tree -> the solver's own control types
// ==========================================================================

/// `numerics.run`, lowered. No existing type in the crate models "a plain
/// transient run's own end time and adjustable step" -
/// `crate::timescheme::LtsControls` is specifically `localEuler`'s pseudo-time
/// ceiling (`SPEC-LIT` §13.2) and would misname this - so this is a new,
/// small one rather than a strained reuse of that.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RunControl {
    pub end_time: Scalar,
    pub delta_t: Scalar,
    /// The two as the case writes them, for a clock that adds its steps.
    pub written: [f64; 2],
    pub adjust_time_step: bool,
    /// Only meaningful when [`Self::adjust_time_step`] is set, and `None`
    /// where the case named none.
    ///
    /// An `Option` rather than a `Scalar` defaulted to zero, because "the
    /// case did not say" and "the case said zero" are different states and
    /// the refusal in `common::refuse_unimplemented_blocks` has to tell them
    /// apart - SPEC-LIT §13.4. Collapsing them with `unwrap_or(0.0)` is what
    /// this field used to do, and it was read by nobody at all.
    pub max_co: Option<Scalar>,
    /// `run.maxDeltaT` (SPEC-LIT 20.12), an `Option` for the same reason.
    pub max_delta_t: Option<Scalar>,
}

/// A window region, resolved to cell indices against the block's own node
/// arrays - the geometric content of a [`PatchWindow`], kept alongside it
/// because `BlockSpec` carries only one `window` slot today and a case may
/// name more than one `mesh.regions` entry.
#[derive(Debug, Clone, PartialEq)]
pub struct WindowRegionSpec {
    pub name: String,
    pub on: String,
    pub window: PatchWindow,
}

/// A `volScalarField`'s worth of a case, before a mesh exists to size its
/// internal field: the uniform initial value plus one resolved
/// [`PatchFieldSpec`] per patch NAME actually present in the mesh (boundary
/// slots plus any window). Once a driver has `n_cells`, building the real
/// `crate::io::fields::RawScalarField` is `vec![internal_uniform; n_cells]`
/// plus this `boundary` map verbatim - `boundary_patterns` stays empty
/// because every pattern here has already been resolved to a concrete patch.
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredScalarField {
    pub name: String,
    pub dimensions: String,
    pub internal_uniform: Scalar,
    pub boundary: BTreeMap<String, PatchFieldSpec>,
}

impl LoweredScalarField {
    /// The `n_cells`-sized [`crate::io::fields::RawScalarField`] this field's
    /// worth of a case becomes, once a mesh exists to size it - see this
    /// type's own doc comment. `boundary_patterns` stays empty: every pattern
    /// here has already been resolved to a concrete patch name by
    /// [`JsonCase::lower`].
    pub fn to_raw(&self, n_cells: usize) -> crate::io::fields::RawScalarField {
        crate::io::fields::RawScalarField {
            name: self.name.clone(),
            dimensions: self.dimensions.clone(),
            internal: vec![self.internal_uniform; n_cells],
            boundary: self.boundary.clone(),
            boundary_patterns: Vec::new(),
        }
    }
}

/// Vector counterpart of [`LoweredScalarField`], for `U`.
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredVectorField {
    pub name: String,
    pub dimensions: String,
    pub internal_uniform: Vec3,
    pub boundary: BTreeMap<String, PatchFieldSpec>,
}

impl LoweredVectorField {
    /// Vector counterpart of [`LoweredScalarField::to_raw`].
    pub fn to_raw(&self, n_cells: usize) -> crate::io::fields::RawVectorField {
        crate::io::fields::RawVectorField {
            name: self.name.clone(),
            dimensions: self.dimensions.clone(),
            internal: vec![self.internal_uniform; n_cells],
            boundary: self.boundary.clone(),
            boundary_patterns: Vec::new(),
        }
    }
}

/// Everything [`JsonCase::lower`] produces. Deliberately not a mesh and not a
/// running solver - wiring either is the B3 agent's job.
pub struct LoweredCase {
    pub name: String,

    pub block: BlockSpec,
    /// Every `mesh.regions` entry, resolved. `block.window` is a COPY of
    /// `windows[0]` when there is exactly one (today's only case
    /// `BlockSpec` can express); a case with more than one window has already
    /// gone through the §13.4 contract by the time this is populated - see
    /// [`JsonCase::lower`].
    pub windows: Vec<WindowRegionSpec>,

    pub nu: Scalar,
    pub fluid: ScalarTransportCoeffs,
    /// `physics.fluid.PrtModel`, resolved - SPEC-LIT S37.4. Kept beside
    /// [`Self::fluid`] rather than inside it because
    /// [`ScalarTransportCoeffs`] is also what `ofgpu-buoyant`/`ofgpu-plume`
    /// carry, and neither implements S37: a field there would be a setting
    /// those two accepted and ignored, which is the S13.4 defect this
    /// project keeps finding.
    pub prt_model: PrtModel,
    /// `physics.fluid.rheology`, resolved - SPEC-LIT §38. Newtonian unless
    /// the case named a closure.
    pub rheology: crate::rheology::RheologyCoeffs,
    pub buoyancy: BuoyancyCoeffs,
    pub wall: WallFunctionCoeffs,
    pub turbulence_model: Option<String>,
    /// `turbulence.kind`, kept so [`Self::to_case_controls`] can route LES:
    /// the selector reads `simulationType`/`LES/model` from the
    /// `momentum_transport` dictionary, which a JSONC case does not have -
    /// dropping the kind here was how `"kind": "LES"` got accepted by the
    /// schema and then answered with "needs simulationType LES", a setting
    /// the JSONC format does not spell.
    pub turbulence_kind: Option<TurbulenceKind>,

    pub turb: TurbulenceControls,
    pub algorithm: AlgorithmControls,
    pub p_solver: SolverControls,
    pub u_solver: SolverControls,
    /// `numerics.relaxation`, verbatim - a driver reading a field this crate
    /// has no dedicated relaxation slot for (a passive scalar, say) still
    /// gets its factor.
    pub relaxation: BTreeMap<String, Scalar>,
    /// `numerics.div`, parsed - `div_for("div(phi,U)")` falls back to the
    /// entry's own `"default"`, exactly as
    /// `crate::io::schemes::FvSchemes::div` falls back to
    /// `divSchemes/default`.
    div: BTreeMap<String, DivEntry>,
    /// `numerics.solvers`, verbatim and ORDERED - the rules themselves, not
    /// just the four equations this layer happened to resolve them for.
    ///
    /// [`Self::p_solver`], [`Self::u_solver`] and `turb.k_solver`/
    /// `turb.epsilon_solver` are the four `lower` resolves eagerly, because
    /// those are the four `CaseControls` has slots for. A driver solving an
    /// equation with no slot - `T` in `ofgpu-lowmach`, anything a later
    /// model adds - had NO way to reach its rule at all, so a case writing
    /// `{ "match": "T", ... }` got `SolverControls::default()` and no
    /// diagnostic. [`Self::solver_for`] is that way.
    pub solvers: Vec<JsonSolverRule>,
    pub grad: GradScheme,
    pub laplacian_sn_grad: SnGradScheme,

    pub run: RunControl,

    /// The ordered rules, verbatim - a driver building a field this layer did
    /// not (turbulence, say) still has the patch-kind and per-field data to
    /// build it from, resolved with the same first-match order via
    /// [`resolve_patch_rule`].
    pub patch_rules: Vec<JsonPatchRule>,

    pub u_field: LoweredVectorField,
    pub p_field: LoweredScalarField,
    /// `None` for an isothermal case - `initial.T` was absent.
    pub t_field: Option<LoweredScalarField>,
    /// `None` when the case does not solve `k` - `initial.k` was absent. Set
    /// together with [`Self::epsilon_field`] by a `kEpsilon` case; a
    /// `kOmega`/`kOmegaSST` one would set [`Self::omega_field`] instead.
    pub k_field: Option<LoweredScalarField>,
    pub epsilon_field: Option<LoweredScalarField>,
    pub omega_field: Option<LoweredScalarField>,
    /// `None` when the case gives no `nut` - the same "derive the wall
    /// treatment from the dissipation field instead" fallback
    /// `crate::field_setup::WallFaces::from_case` already applies to an
    /// OpenFOAM case with no `nut` file.
    pub nut_field: Option<LoweredScalarField>,
    /// SPEC-LIT §58.1 (T20-TRB-02a): Spalart-Allmaras's working variable,
    /// `None` when `initial.nuTilda` is absent. A wall rule that does not
    /// state it takes `fixedValue 0` (§56.7), whatever `wallTreatment` says.
    pub nu_tilda_field: Option<LoweredScalarField>,
    /// SPEC-LIT §89.1/§91.1 (T20-TRB-02a): the intermittency, `None` when
    /// `initial.gamma` is absent; a wall rule that does not state it takes
    /// `zeroGradient` (Langtry & Menter 2009).
    pub gamma_field: Option<LoweredScalarField>,
    /// SPEC-LIT §89.1 (T20-TRB-02a): the transported onset momentum-thickness
    /// Reynolds number, `None` when `initial.ReThetat` is absent; a wall
    /// rule that does not state it takes `zeroGradient`.
    pub re_thetat_field: Option<LoweredScalarField>,

    pub output: Option<JsonOutput>,

    /// `sources[]`, resolved to the same [`crate::sources::SourceSpec`] the
    /// OpenFOAM `constant/fvSources` route ([`crate::sources::read_sources`])
    /// produces - one registry, two ways to name an entry in it. Empty for
    /// every case that names no `sources` block.
    pub sources: Vec<crate::sources::SourceSpec>,
    /// `motion`, lowered - SPEC-LIT 105.12. `None` for every case that names
    /// no `motion` block.
    pub motion: Option<LoweredMotion>,
    /// SPEC-LIT 119.3: `mesh.wedge`, lowered onto the 119.0
    /// [`crate::blockgen::WedgeSpec`]. `None` for every case without
    /// `mesh.wedge` - [`Self::build_host_mesh`] then builds exactly what
    /// `crate::blockgen::build_mesh(&self.block)` always built.
    pub wedge: Option<crate::blockgen::WedgeSpec>,
    /// SPEC-LIT 157.3: `mesh.sector`, lowered onto the gatemesh
    /// [`crate::dust::gatemesh::SectorSpec`]. `None` for every case without
    /// `mesh.sector` - [`Self::build_host_mesh`] then builds exactly what it
    /// always built.
    pub sector: Option<crate::dust::gatemesh::SectorSpec>,
    /// SPEC-LIT §122.6: `physics.compressible`, lowered onto §122.1's gas and
    /// validated (the `cp` check included). `None` for every case without
    /// the block.
    pub compressible: Option<crate::compressible::thermo::PerfectGas>,
    /// SPEC-LIT §137.2: the `parcels` block, lowered onto the library's
    /// settings. `None` for every case without the block.
    pub parcels: Option<crate::io::case_parcels::LoweredParcels>,
    /// SPEC-LIT §137.2: the `species`, `chemistry` and `combustion` blocks,
    /// lowered onto one config (§137.7). `None` for every case without them.
    pub chem: Option<crate::io::case_chem::LoweredChem>,
    /// SPEC-LIT §133.13: a species block without chemistry, lowered. None for
    /// every other case.
    pub mixture: Option<crate::io::case_chem::LoweredMixture>,
    /// SPEC-LIT §137.2: the `radiation` block, lowered onto the library's
    /// settings (§137.8). `None` for every case without the block.
    pub radiation: Option<crate::io::case_rad::LoweredRadiation>,
    /// SPEC-LIT §165.4: `turbulence.coeffs`, by their dictionary names, in
    /// the case's (BTreeMap) order. Empty for every case that names no
    /// coefficients.
    pub turbulence_coeffs: Vec<(String, f64)>,
    /// SPEC-LIT §157.4: the `dust` block beside a `combustion.model` FSC or
    /// TFC, lowered onto the DST-06 config. `None` for every case that is
    /// not a dust one - then [`Self::chem`] is exactly what it always was.
    pub dust: Option<crate::io::case_dust::LoweredDust>,
    /// SPEC-LIT §159.9: the `dust.cloud` block, lowered onto the cloud's
    /// config (DST-14). `None` for every case without the block.
    /// `ofgpu-lowmach` is the one driver that runs Phase B (SPEC-LIT
    /// §159.10); every other one refuses a case that states it, through
    /// [`Self::refuse_cloud`].
    pub cloud: Option<crate::io::case_dust::LoweredCloud>,
    /// SPEC-LIT §158.8: the `vent` block, lowered onto the one-domain vent's
    /// spec. `None` for every case without the block.
    pub vent: Option<crate::dust::vent::VentSpec>,
    /// SPEC-LIT §20.12: the `vof` block, lowered. `None` for every case
    /// without the block.
    pub vof: Option<crate::io::case_vof::LoweredVof>,
    /// SPEC-LIT §20.12: `alpha.<phase1>`; `Some` exactly when [`Self::vof`]
    /// is.
    pub alpha_field: Option<LoweredScalarField>,
    /// SPEC-LIT 125.8.1: `initial.regions`, in file order - a later entry
    /// overrides an earlier one where their boxes overlap. Empty for every
    /// case without the block.
    pub initial_regions: Vec<LoweredInitialRegion>,
    /// SPEC-LIT §158.10: the polyMesh `mesh.kind: "polymesh"` names, read
    /// once in [`JsonCase::lower`] with its patches' type strings set from
    /// the case's rules. `None` for every other case - then
    /// [`Self::block`] is the mesh's spec, as it always was; for a polymesh
    /// case [`Self::block`] stays [`BlockSpec::default`] and
    /// [`Self::windows`] stays empty.
    pub poly_mesh: Option<crate::io::polymesh::PolyMeshRaw>,
}

/// One lowered `initial.regions` entry (SPEC-LIT 125.8.1): the cell-centre
/// box and the fields it states, `f64` in BOTH builds - the override is
/// decided and applied on the host, from f64 cell centres, before any GPU
/// work, so the half-stated precision the `single` build runs at cannot
/// move a cell between two regions.
pub struct LoweredInitialRegion {
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub u: Option<[f64; 3]>,
    pub p: Option<f64>,
    pub t: Option<f64>,
    /// Phase 1's fraction (SPEC-LIT 20.12), in a case with a `vof` block.
    pub alpha: Option<f64>,
}

impl LoweredCase {
    /// SPEC-LIT §58.1 (T20-TRB-02a): the stated turbulence field named as a
    /// model's `transported_fields()` (or `nut`) names it - `Some` for a
    /// field among `k`, `epsilon`, `omega`, `nut`, `nuTilda`, `gamma` and
    /// `ReThetat` that this case states, `None` for an absent field or any
    /// other name.
    pub fn turbulence_field(&self, name: &str) -> Option<&LoweredScalarField> {
        match name {
            "k" => self.k_field.as_ref(),
            "epsilon" => self.epsilon_field.as_ref(),
            "omega" => self.omega_field.as_ref(),
            "nut" => self.nut_field.as_ref(),
            "nuTilda" => self.nu_tilda_field.as_ref(),
            "gamma" => self.gamma_field.as_ref(),
            "ReThetat" => self.re_thetat_field.as_ref(),
            _ => None,
        }
    }

    /// SPEC-LIT §137.7: a driver's refusal of a case that states species,
    /// chemistry or combustion. Every driver but `ofgpu-lowmach` (§133.11)
    /// would ignore them; `Ok` for every case without them.
    pub fn refuse_chemistry(&self) -> Result<()> {
        // SPEC-LIT §133.13: a non-reacting species case is refused the same
        // way - ofgpu-lowmach is its one driver too.
        if self.chem.is_some() || self.mixture.is_some() {
            Err(crate::io::case_chem::refuse_chemistry_case("species"))
        } else {
            Ok(())
        }
    }

    /// SPEC-LIT §157.4: a driver's refusal of a case that states the dust
    /// model (DST-06). Every driver but `ofgpu-lowmach` (part 3 of that
    /// unit) would ignore it; `Ok` for every case without the block.
    pub fn refuse_dust(&self) -> Result<()> {
        match self.dust {
            Some(_) => Err(crate::io::case_dust::refuse_dust_case("dust")),
            None => Ok(()),
        }
    }

    /// SPEC-LIT §158.8: a driver's refusal of a case that states the
    /// one-domain vent (DST-09). Every driver but `ofgpu-compressible` would
    /// ignore it; `Ok` for every case without the block.
    pub fn refuse_vent(&self) -> Result<()> {
        match self.vent {
            Some(_) => Err(Error::Refused(
                "vent: the vent block is run by ofgpu-compressible only; this driver \
                 would ignore it (SPEC-LIT §158.8)"
                    .into(),
            )),
            None => Ok(()),
        }
    }

    /// SPEC-LIT §125.8.3: a driver's refusal of a case that states the gas
    /// block (`physics.compressible`, §122.6). Only `ofgpu-compressible` runs
    /// it; every other driver would solve another problem with the gas law
    /// dropped. `Ok` for every case without the block.
    pub fn refuse_compressible(&self) -> Result<()> {
        match self.compressible {
            Some(_) => Err(Error::Refused(
                "physics.compressible: the gas block is run by ofgpu-compressible only; \
                 this driver would ignore it (SPEC-LIT §122.6, §125.8.3)"
                    .into(),
            )),
            None => Ok(()),
        }
    }

    /// SPEC-LIT §20.12: a driver's refusal of a case that states the `vof`
    /// block. Only `ofgpu-vof` solves two phases; `Ok` for every case without
    /// the block.
    pub fn refuse_vof(&self) -> Result<()> {
        match self.vof {
            Some(_) => Err(Error::Refused(
                "vof: the vof block is run by ofgpu-vof (SPEC-LIT 20.12); this driver solves \
                 one phase"
                    .into(),
            )),
            None => Ok(()),
        }
    }

    /// SPEC-LIT §137.6: a driver's refusal of a case that states parcels.
    /// Only `ofgpu-lowmach` carries a case's parcels (§137.10, CHR-26), so a
    /// run of any other driver would ignore them; `Ok` for every case without
    /// the block. A case stating a dust cloud (§159.9) is refused too, by
    /// [`Self::refuse_cloud`].
    pub fn refuse_parcels(&self) -> Result<()> {
        self.refuse_cloud()?;
        match self.parcels {
            Some(_) => Err(crate::io::case_parcels::refuse_parcel_case("parcels")),
            None => Ok(()),
        }
    }

    /// SPEC-LIT §159.10: a driver's refusal of a case that states a dust
    /// cloud. `ofgpu-lowmach` is the one driver that runs Phase B (SPEC-LIT
    /// §159.10); a run of any other driver would ignore the cloud, so it
    /// refuses the case instead. `Ok` for every case without the block.
    pub fn refuse_cloud(&self) -> Result<()> {
        if self.cloud.is_some() {
            return Err(Error::Refused(
                "dust.cloud: this case states a dust cloud; ofgpu-lowmach is the one \
                 driver that runs Phase B (SPEC-LIT §159.10)"
                    .into(),
            ));
        }
        Ok(())
    }

    /// SPEC-LIT §137.8: a driver's refusal of a case that states radiation.
    /// No driver but `ofgpu-lowmach` carries the P1/fvDOM solves its energy
    /// equation is asking for, so a run elsewhere would ignore the block;
    /// `Ok` for every case without it.
    pub fn refuse_radiation(&self) -> Result<()> {
        match self.radiation {
            Some(_) => Err(crate::io::case_rad::refuse_radiation_case("radiation")),
            None => Ok(()),
        }
    }

    /// The raw polyMesh [`Self::build_host_mesh`] builds its mesh from - the
    /// lattice of SPEC-LIT 117.4 is laid from it (VIO-05a). The patch names
    /// are the builder's; the map reads the faces and points only, in the
    /// mesh's own face order.
    pub fn build_raw_mesh(&self) -> Result<crate::io::polymesh::PolyMeshRaw> {
        // SPEC-LIT §158.10: a polymesh case's mesh is the file it named.
        if let Some(raw) = &self.poly_mesh {
            return Ok(raw.clone());
        }
        match (&self.wedge, &self.sector) {
            (None, None) => crate::blockgen::raw_mesh(&self.block),
            (Some(w), _) => crate::blockgen::raw_wedge_mesh(w),
            (None, Some(s)) => crate::dust::gatemesh::raw_sector_mesh(s),
        }
    }

    /// The mesh this case runs on. Without `mesh.wedge`: exactly
    /// `crate::blockgen::build_mesh(&self.block)`, bit for bit what every
    /// driver built before SPEC-LIT 119.3. With it: the 119.0 wedge mesh of
    /// the lowered [`crate::blockgen::WedgeSpec`], with the patches carrying
    /// the CASE'S OWN boundary names (inner<-xmin, outer<-xmax, zmin, zmax,
    /// back<-ymin, front<-ymax) and `HostMesh::wedge` set - 119.1's
    /// derivation ran on it. On a pipe (`bounds.min[0] == 0`) the 119.0 mesh
    /// writes no patch on the axis, so the `xmin` name stands for no patch
    /// and no lowered field carries a boundary entry under it.
    pub fn build_host_mesh(&self) -> Result<crate::mesh::HostMesh> {
        // SPEC-LIT §158.10: the polyMesh the case named, about the GLOBAL
        // origin as the block route builds it (not `build_host_mesh_local`).
        if let Some(raw) = &self.poly_mesh {
            return crate::io::polymesh::build_host_mesh(raw);
        }
        let Some(w) = &self.wedge else {
            if let Some(s) = &self.sector {
                // SPEC-LIT 157.3: the sector mesh; the case's own patch
                // names and classes are already on the spec the lowering
                // built, so the geometry comes back under them untouched.
                return crate::dust::gatemesh::build_sector_mesh(s);
            }
            return crate::blockgen::build_mesh(&self.block);
        };
        let mut hm = crate::blockgen::build_wedge_mesh(w)?;
        // 119.0's patch order: inner (absent on a pipe), outer, zmin, zmax,
        // back, front. The case's six slot names, in the same order. The
        // names ride alone - the kinds come from the type strings, which the
        // lowering already put the case's classes on, so the geometry and
        // the 119.1 derivation this side of the rename are untouched.
        let case_names = [
            &self.block.patch_name[0], // inner <- xmin
            &self.block.patch_name[1], // outer <- xmax
            &self.block.patch_name[4], // zmin  <- zmin
            &self.block.patch_name[5], // zmax  <- zmax
            &self.block.patch_name[2], // back  <- ymin
            &self.block.patch_name[3], // front <- ymax
        ];
        let skip = case_names.len() - hm.patches.len();
        for (p, name) in hm.patches.iter_mut().zip(case_names[skip..].iter()) {
            p.name = (*name).clone();
        }
        Ok(hm)
    }

    /// The `divSchemes` entry for `key` (`"div(phi,U)"`, ...), falling back to
    /// the case's own `"default"` and then to [`DivEntry::UPWIND`] if the case
    /// gave no default at all - which cannot happen through [`JsonCase::lower`]
    /// (`numerics.div.default` is required there) but keeps this fallible-free
    /// for a caller holding a `LoweredCase` built some other way.
    pub fn div_for(&self, key: &str) -> DivEntry {
        self.div
            .get(key)
            .or_else(|| self.div.get("default"))
            .copied()
            .unwrap_or(DivEntry::UPWIND)
    }

    /// The `numerics.div` entry for `key` **only if the case named it**, with
    /// no fall back to `"default"`.
    ///
    /// [`Self::div_for`] is right for an equation the case is expected to
    /// have an opinion about; this is for one where the DRIVER's own
    /// documented default is better than the case's catch-all `default`
    /// entry - a species convection, whose SPEC-LIT S19 default is bounded
    /// upwind while a case's `"default": "Gauss upwind"` is not bounded.
    /// Falling back there would change the physics of every case that never
    /// mentioned species at all.
    pub fn div_named(&self, key: &str) -> Option<DivEntry> {
        self.div.get(key).copied()
    }

    /// The `numerics.solvers` rule that governs `var`, resolved with the
    /// SAME first-match-wins order [`resolve_patch_rule`] uses - the JSONC
    /// twin of `crate::io::case::read_solver_controls`.
    ///
    /// A `var` no rule matches keeps [`SolverControls::default`], exactly as
    /// an OpenFOAM case with no `solvers/<var>` entry does. Use it for every
    /// equation a driver actually assembles, by that equation's OWN name:
    /// handing the energy equation `p_solver` because `p_solver` was the one
    /// already resolved is the substitution SPEC-LIT §13.4 forbids.
    pub fn solver_for(&self, var: &str) -> Result<SolverControls> {
        solver_for(&self.solvers, var)
    }

    /// [`Self::solver_for`] with the pattern of the rule that governs `var`,
    /// and `None` where no rule matches - for a driver whose refusal has to
    /// name the rule (SPEC-LIT 20.12).
    pub fn solver_rule_for(&self, var: &str) -> Result<Option<(String, SolverControls)>> {
        for rule in &self.solvers {
            if Regex::new(&rule.pattern).map_err(Error::Config)?.is_match(var) {
                return Ok(Some((rule.pattern.clone(), self.solver_for(var)?)));
            }
        }
        Ok(None)
    }

    /// `numerics.relaxation`'s entry for `var`, or `fallback`.
    ///
    /// By the field's OWN name, for the same reason [`Self::solver_for`] is:
    /// `numerics.relaxation` is a map keyed per equation, and a driver
    /// reading `U`'s factor for `T` would be reading one equation's setting
    /// for another.
    pub fn relax_for(&self, var: &str, fallback: Scalar) -> Scalar {
        self.relaxation.get(var).copied().unwrap_or(fallback)
    }

    /// The solver's own [`CaseControls`], field for field the same as
    /// [`crate::io::case::read_case_controls`] builds from an OpenFOAM case
    /// directory - this is the piece that lets a driver run from either
    /// format through the SAME `CaseControls`-shaped code from here on. Every
    /// field a JSONC case has no dictionary for (`momentum_transport`,
    /// `schemes`, `residual_control`, `lts`) keeps `CaseControls::default`'s
    /// value, which is exactly what an OpenFOAM case with no matching
    /// dictionary file gets too - see `read_case_controls`'s own "fails only
    /// if `case_dir` is not an OpenFOAM case; everything else falls back to
    /// the OpenFOAM default".
    pub fn to_case_controls(&self) -> CaseControls {
        let mut c = CaseControls {
            nu: self.nu,
            rheology: self.rheology,
            turb: self.turb,
            wall: self.wall,
            buoyancy: self.buoyancy,
            model_name: self.turbulence_model.clone().unwrap_or_default(),
            p_solver: self.p_solver,
            u_solver: self.u_solver,
            algorithm: self.algorithm,
            // SPEC-LIT §57.10 guard 2 judges the entry the momentum
            // equation runs (T20-TRB-02b, docs/17 A155).
            json_u_conv: Some(self.div_for("div(phi,U)")),
            ..CaseControls::default()
        };
        if self.run.end_time > 0.0 {
            c.write_time = format_time_name(self.run.end_time);
        }
        // The SAME selector and coefficient readers the OpenFOAM format uses
        // read a JSONC case, from the dictionary synthesised for it.
        if let Some(src) = self.synthesise_momentum_transport() {
            match crate::io::dict::FoamDict::parse(&src, "<jsonc turbulence>") {
                Ok(d) => c.momentum_transport = d,
                // Unreachable for the strings this format can produce; a
                // parse failure here would be a bug in the synthesis, not in
                // the case, so surface it as the model name and let the
                // selector produce its own section-13.4 error downstream.
                Err(_) => {}
            }
        }
        c
    }

    /// The `momentumTransport` text a JSONC case stands for (SPEC-LIT
    /// §165.4), or `None` for a RAS case that states no coefficients: its
    /// selector falls back to `model_name`, already set. A stated coefficient
    /// goes where the dictionary route reads it - `<model>Coeffs { }` for the
    /// readers built on `model_coeff` and `les_coeff`, `RAS { }` itself for
    /// the three models whose own readers look nowhere else.
    fn synthesise_momentum_transport(&self) -> Option<String> {
        use crate::models::registry::{json_coeff_keys, JsonModelKind};
        let model = self.turbulence_model.as_deref().unwrap_or("");
        let lines = |before: &str, after: &str| -> String {
            self.turbulence_coeffs.iter().map(|(k, v)| format!("{before}{k} {v};{after}")).collect()
        };
        match self.turbulence_kind? {
            TurbulenceKind::Les if self.turbulence_coeffs.is_empty() => {
                Some(format!("simulationType LES;\nLES {{ model {model}; }}\n"))
            }
            TurbulenceKind::Les => Some(format!(
                "simulationType LES;\nLES {{ model {model}; {model}Coeffs {{ {}}} }}\n",
                lines("", " ")
            )),
            TurbulenceKind::Ras if self.turbulence_coeffs.is_empty() => None,
            TurbulenceKind::Ras => {
                let flat = matches!(
                    json_coeff_keys(JsonModelKind::Ras, model),
                    Some(("SpalartAllmaras" | "kOmegaSSTLM" | "kOmegaSSTGamma", _))
                );
                Some(if flat {
                    format!(
                        "simulationType RAS;\nRAS\n{{\n    model {model};\n{}}}\n",
                        lines("    ", "\n")
                    )
                } else {
                    format!(
                        "simulationType RAS;\nRAS\n{{\n    model {model};\n    {model}Coeffs\n    \
                         {{\n{}    }}\n}}\n",
                        lines("        ", "\n")
                    )
                })
            }
        }
    }

    /// SPEC-LIT 125.8.1: apply [`Self::initial_regions`] to the three initial
    /// fields the driver has read, in order - a later region overrides an
    /// earlier one where their boxes overlap - and return the selected cell
    /// count of each region. Every cell `c` whose ABSOLUTE centre
    /// `x = hm.origin + f64::from(hm.c[c])` lies inside the box, closed on
    /// both ends (`min[k] <= x[k] <= max[k]`, each component widened to f64
    /// before the compare), takes the region's stated values, `as Scalar` -
    /// the same conversion every stated field value in this reader makes. A
    /// region that selects no cell is refused: a box that misses the mesh
    /// says a state the run will never see, which is the §13.4 defect in
    /// region form.
    pub fn apply_initial_regions(
        &self,
        hm: &crate::mesh::HostMesh,
        u: &mut crate::io::fields::RawVectorField,
        p: &mut crate::io::fields::RawScalarField,
        t: &mut crate::io::fields::RawScalarField,
    ) -> Result<Vec<usize>> {
        self.for_each_region_cell(hm, |r, c| {
            set_region_flow(r, c, u, p);
            if let Some(v) = r.t {
                t.internal[c] = v as Scalar;
            }
        })
    }

    /// [`Self::apply_initial_regions`] for a two-phase case (SPEC-LIT
    /// 20.12): the same cells, `alpha` too, and `T` only where the case has
    /// one.
    pub fn apply_initial_regions_with_alpha(
        &self,
        hm: &crate::mesh::HostMesh,
        u: &mut crate::io::fields::RawVectorField,
        p: &mut crate::io::fields::RawScalarField,
        mut t: Option<&mut crate::io::fields::RawScalarField>,
        alpha: &mut crate::io::fields::RawScalarField,
    ) -> Result<Vec<usize>> {
        self.for_each_region_cell(hm, |r, c| {
            set_region_flow(r, c, u, p);
            if let (Some(v), Some(t)) = (r.t, t.as_mut()) {
                t.internal[c] = v as Scalar;
            }
            if let Some(v) = r.alpha {
                alpha.internal[c] = v as Scalar;
            }
        })
    }

    /// The one cell test of `initial.regions`: `set(region, cell)` for every
    /// selected cell, in region order, and the count each region selected.
    fn for_each_region_cell(
        &self,
        hm: &crate::mesh::HostMesh,
        mut set: impl FnMut(&LoweredInitialRegion, usize),
    ) -> Result<Vec<usize>> {
        let mut counts = Vec::with_capacity(self.initial_regions.len());
        for (i, r) in self.initial_regions.iter().enumerate() {
            let mut n = 0usize;
            for c in 0..hm.n_cells {
                let x = hm.origin + hm.c[c].to_dvec3();
                let xr = [x.x, x.y, x.z];
                if (0..3).any(|k| r.min[k] > xr[k] || xr[k] > r.max[k]) {
                    continue;
                }
                set(r, c);
                n += 1;
            }
            if n == 0 {
                return Err(Error::Config(format!(
                    "initial.regions[{i}]: the box selects no cell of this mesh (SPEC-LIT 125.8.1)"
                )));
            }
            counts.push(n);
        }
        Ok(counts)
    }
}

/// A region's `U` and `p` in cell `c`.
fn set_region_flow(
    r: &LoweredInitialRegion,
    c: usize,
    u: &mut crate::io::fields::RawVectorField,
    p: &mut crate::io::fields::RawScalarField,
) {
    if let Some(v) = r.u {
        u.internal[c] = to_vec3(v);
    }
    if let Some(v) = r.p {
        p.internal[c] = v as Scalar;
    }
}

// -------------------------------------------------------------------- mesh

/// `-x +x -y +y -z +z`, `BlockSpec`'s own slot order.
const SLOT_NAMES: [&str; 6] = ["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"];

fn slot_of(on: &str) -> Result<usize> {
    SLOT_NAMES
        .iter()
        .position(|s| *s == on)
        .ok_or_else(|| {
            Error::Config(format!(
                "mesh.regions[].on: \"{on}\" is not one of {}",
                SLOT_NAMES.join(", ")
            ))
        })
}

/// The two axis indices (0 = x, 1 = y, 2 = z) a slot's faces are spanned by,
/// in the `(fast, slow)` order `crate::blockgen::PatchWindow`'s own doc
/// comment gives for `boundary_quad`'s decomposition: `(j, k)` on `-x`/`+x`,
/// `(i, k)` on `-y`/`+y`, `(i, j)` on `-z`/`+z`.
fn tangential_axes(slot: usize) -> (usize, usize) {
    match slot {
        0 | 1 => (1, 2), // -x / +x : (y, z)
        2 | 3 => (0, 2), // -y / +y : (x, z)
        _ => (0, 1),     // -z / +z : (x, y)
    }
}

/// The half-open cell-index range along one axis whose cell CENTRES fall
/// inside `[lo, hi]` - the same criterion `crate::blockgen`'s own
/// `centred_cell_range` uses for the plume's hot-inlet window, generalised from
/// a centre-and-width pair to an explicit `[lo, hi]` because a JSON region is
/// given as a box, not a centre and a side length. Falls back to the single
/// cell nearest the box's own centre when the box is narrower than one cell,
/// so a thin window never silently disappears.
fn cell_range_from_bounds(nodes: &[Scalar], lo: Scalar, hi: Scalar) -> (usize, usize) {
    let n = nodes.len().saturating_sub(1);
    if n == 0 {
        return (0, 0);
    }
    let mid = |i: usize| 0.5 * (nodes[i] + nodes[i + 1]);

    let mut a = n;
    let mut b = 0;
    for i in 0..n {
        let c = mid(i);
        if c >= lo && c <= hi {
            a = a.min(i);
            b = i + 1;
        }
    }
    if a < b {
        return (a, b);
    }

    let centre = 0.5 * (lo + hi);
    let mut best = 0;
    let mut best_d = Scalar::MAX;
    for i in 0..n {
        let d = (mid(i) - centre).abs();
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    (best, best + 1)
}

/// OpenFOAM's own boundary-patch class (`wall`/`patch`) for one of this
/// format's `patches[].kind` presets - `crate::mesh::PatchKind::from_type`
/// is what reads it back.
pub(crate) fn patch_class(kind: PatchPresetKind) -> &'static str {
    match kind {
        PatchPresetKind::Wall => "wall",
        PatchPresetKind::Inlet | PatchPresetKind::Open => "patch",
        // SPEC-LIT §122.6: open boundaries of OpenFOAM's generic class.
        PatchPresetKind::Farfield | PatchPresetKind::SupersonicInlet => "patch",
        // SPEC-LIT §34.1: these two are recognised by `PatchKind::from_type`
        // (`src/mesh.rs`) directly, so the JSON kind name and the OpenFOAM
        // type string this reader writes into `BlockSpec.patch_type` are the
        // same word - unlike wall/inlet/open, which fold onto OpenFOAM's own
        // "wall"/"patch" class.
        PatchPresetKind::Empty => "empty",
        PatchPresetKind::Symmetry => "symmetry",
        // SPEC-LIT 119.3: recognised by `PatchKind::from_type` (src/mesh.rs)
        // directly, like empty/symmetry - the JSON kind name and the OpenFOAM
        // type string are the same word.
        PatchPresetKind::Wedge => "wedge",
    }
}

/// `mesh.grading.{x,y,z}`, applied to one already-built (uniform) axis.
///
/// `grading` absent for this axis leaves it exactly as `build_block`'s own
/// `axis` closure made it - the bit-identity a case without grading owes
/// (`a_case_without_grading_lowers_to_the_same_mesh_as_before`). A present
/// entry with `expansion <= 0` is SPEC-LIT §13.4: not a menu of alternatives
/// (any positive ratio is physical), so [`unsupported`]'s `available` list is
/// empty and the named fallback is the uniform axis this reader would have
/// built without the `grading` block at all.
fn apply_axis_grading(name: &str, axis: &mut GradedAxis, grading: Option<&JsonGradingAxis>) -> Result<()> {
    let Some(g) = grading else { return Ok(()) };

    if g.expansion > 0.0 {
        axis.expansion = g.expansion as Scalar;
        axis.two_sided = g.two_sided;
        return Ok(());
    }

    let uniform = unsupported(
        &format!("mesh.grading.{name}.expansion"),
        &g.expansion.to_string(),
        &[],
        "uniform grading (expansion = 1, the axis's un-graded default)",
        (1.0 as Scalar, false),
    )?;
    axis.expansion = uniform.0;
    axis.two_sided = uniform.1;
    Ok(())
}

/// SPEC-LIT §34.1: a per-field BC on an `empty`/`symmetry` rule is a §13.4
/// error naming the field - checked statically over every `patches[]` rule,
/// independent of whether this particular case even solves that field. The
/// constraint decides every field for the patch it matches
/// (`field_setup::topology_override` overrides whatever a field spec says
/// there regardless), so a rule that ALSO names one has misunderstood
/// something the reader can catch rather than something worth silently
/// discarding.
fn validate_constraint_rules(patches: &[JsonPatchRule]) -> Result<()> {
    for rule in patches {
        if !matches!(
            rule.kind,
            PatchPresetKind::Empty | PatchPresetKind::Symmetry | PatchPresetKind::Wedge
        ) {
            continue;
        }
        let kind_name = patch_class(rule.kind);
        // SPEC-LIT 119.3 names its section on the wedge rule's refusals;
        // §34.1's two keep the message they always had.
        let section = if rule.kind == PatchPresetKind::Wedge {
            " (SPEC-LIT 119.3)"
        } else {
            ""
        };
        let reject = move |field: &str| -> Error {
            Error::Config(format!(
                "patches: rule \"{}\" has kind \"{kind_name}\" - a CONSTRAINT, not a \
                 boundary condition - but also sets \"{field}\"; the constraint decides \
                 every field on this patch, so remove the \"{field}\" entry{section}",
                rule.pattern
            ))
        };
        if rule.u.is_some() {
            return Err(reject("U"));
        }
        if rule.p.is_some() {
            return Err(reject("p"));
        }
        if rule.t.is_some() {
            return Err(reject("T"));
        }
        if rule.alpha.is_some() {
            return Err(reject("alpha"));
        }
        if rule.turbulence.is_some() {
            return Err(reject("turbulence"));
        }
        if rule.k.is_some() {
            return Err(reject("k"));
        }
        if rule.epsilon.is_some() {
            return Err(reject("epsilon"));
        }
        if rule.omega.is_some() {
            return Err(reject("omega"));
        }
        if rule.nut.is_some() {
            return Err(reject("nut"));
        }
        if rule.nu_tilda.is_some() {
            return Err(reject("nuTilda"));
        }
        if rule.gamma.is_some() {
            return Err(reject("gamma"));
        }
        if rule.re_thetat.is_some() {
            return Err(reject("ReThetat"));
        }
        if rule.wall_treatment.is_some() {
            return Err(reject("treatment"));
        }
        if rule.ks.is_some() {
            return Err(reject("Ks"));
        }
        if rule.cs.is_some() {
            return Err(reject("Cs"));
        }
    }
    Ok(())
}

/// SPEC-LIT 119.3's refusal list for the `wedge` constraint kind, checked
/// BEFORE any mesh is built - every entry a `Error::Config` whose message
/// names the JSON path and this section. A case without `mesh.wedge` only
/// meets the first bullet (a `wedge` rule somewhere - a box has no wedge
/// sides); a wedge case meets the rest.
fn validate_wedge_rules(mesh: &JsonMesh, patches: &[JsonPatchRule]) -> Result<()> {
    let names = [
        mesh.boundaries.xmin.clone(),
        mesh.boundaries.xmax.clone(),
        mesh.boundaries.ymin.clone(),
        mesh.boundaries.ymax.clone(),
        mesh.boundaries.zmin.clone(),
        mesh.boundaries.zmax.clone(),
    ];
    for (slot, name) in names.iter().enumerate() {
        let rule = resolve_patch_rule(patches, name)?;
        let wedge_rule = rule.kind == PatchPresetKind::Wedge;
        match (&mesh.wedge, wedge_rule, slot) {
            // A `wedge` rule on a mesh with no `mesh.wedge` block.
            (None, true, _) => {
                return Err(Error::Config(format!(
                    "mesh.boundaries.{}: patch \"{name}\" resolves to a \"wedge\" rule \
                     but the mesh has no mesh.wedge block - a box has no wedge sides \
                     (SPEC-LIT 119.3)",
                    SLOT_NAMES[slot]
                )));
            }
            // On a wedge mesh `ymin` and `ymax` must BOTH resolve to a
            // `wedge` rule - they ARE the wedge's two sides.
            (Some(_), false, 2 | 3) => {
                return Err(Error::Config(format!(
                    "mesh.boundaries.{}: patch \"{name}\" does not resolve to a \
                     \"wedge\" rule, but on a wedge mesh both y slots are the wedge's \
                     two sides and must (SPEC-LIT 119.3)",
                    SLOT_NAMES[slot]
                )));
            }
            // ... and no OTHER boundary may resolve to one.
            (Some(_), true, 0 | 1 | 4 | 5) => {
                return Err(Error::Config(format!(
                    "mesh.boundaries.{}: patch \"{name}\" resolves to a \"wedge\" rule, \
                     but on a wedge mesh only the y slots (the wedge's two sides) may \
                     (SPEC-LIT 119.3)",
                    SLOT_NAMES[slot]
                )));
            }
            _ => {}
        }
    }

    let Some(w) = &mesh.wedge else { return Ok(()) };

    if mesh.cells[1] != 1 {
        return Err(Error::Config(format!(
            "mesh.cells[1] is {} - a wedge is one cell across the circumferential \
             direction, whose extent is mesh.wedge.angle's, not this axis's \
             (SPEC-LIT 119.3)",
            mesh.cells[1]
        )));
    }
    if mesh.bounds.min[1] != 0.0 || mesh.bounds.max[1] != 0.0 {
        return Err(Error::Config(format!(
            "mesh.bounds: min[1] = {} and max[1] = {} must both be 0 on a wedge mesh - \
             the circumferential extent is the angle's, and a second statement of it \
             could only disagree (SPEC-LIT 119.3)",
            mesh.bounds.min[1], mesh.bounds.max[1]
        )));
    }
    if mesh.bounds.min[0] < 0.0 {
        return Err(Error::Config(format!(
            "mesh.bounds: min[0] = {} is below 0 - the radius starts at 0 (a pipe) or \
             above (an annulus), never below (SPEC-LIT 119.3)",
            mesh.bounds.min[0]
        )));
    }
    if !(w.angle.is_finite() && w.angle > 0.0 && w.angle < 180.0) {
        return Err(Error::Config(format!(
            "mesh.wedge.angle: {} - the FULL wedge angle in degrees must be finite and \
             strictly between 0 and 180 (SPEC-LIT 119.3)",
            w.angle
        )));
    }
    if !mesh.regions.is_empty() {
        return Err(Error::Config(format!(
            "mesh.regions: {} region(s) on a wedge mesh - a wedge carries no region \
             windows (SPEC-LIT 119.3)",
            mesh.regions.len()
        )));
    }
    for pair in &mesh.cyclic {
        let axis = cyclic_axis_of(&names, pair)?;
        if axis != 2 {
            return Err(Error::Config(format!(
                "mesh.cyclic: the pair '{}/{}' spans the {} axis - on a wedge mesh only \
                 a zmin/zmax pair exists, the 119.0 one (SPEC-LIT 119.3)",
                pair.a,
                pair.b,
                ["x", "y", "z"][axis]
            )));
        }
    }
    Ok(())
}

fn build_block(mesh: &JsonMesh, patches: &[JsonPatchRule]) -> Result<(BlockSpec, Vec<WindowRegionSpec>)> {
    // SPEC-LIT §158.10: a polymesh case never reaches here (`JsonCase::lower`
    // takes the polyMesh route first); this guard is the type's own answer.
    if mesh.kind == MeshKind::Polymesh {
        return Err(Error::Config(
            "mesh.kind: \"polymesh\" has no block to build - the mesh is the polyMesh \
             mesh.path names (SPEC-LIT §158.10)"
                .to_string(),
        ));
    }

    validate_constraint_rules(patches)?;
    validate_wedge_rules(mesh, patches)?;

    let axis = |lo: f64, hi: f64, n: u32| GradedAxis {
        lo: lo as Scalar,
        hi: hi as Scalar,
        n: n as usize,
        expansion: 1.0,
        two_sided: false,
    };

    let mut block = BlockSpec {
        x: axis(mesh.bounds.min[0], mesh.bounds.max[0], mesh.cells[0]),
        y: axis(mesh.bounds.min[1], mesh.bounds.max[1], mesh.cells[1]),
        z: axis(mesh.bounds.min[2], mesh.bounds.max[2], mesh.cells[2]),
        ..BlockSpec::default()
    };

    if let Some(g) = &mesh.grading {
        apply_axis_grading("x", &mut block.x, g.x.as_ref())?;
        apply_axis_grading("y", &mut block.y, g.y.as_ref())?;
        apply_axis_grading("z", &mut block.z, g.z.as_ref())?;
    }

    let names = [
        mesh.boundaries.xmin.clone(),
        mesh.boundaries.xmax.clone(),
        mesh.boundaries.ymin.clone(),
        mesh.boundaries.ymax.clone(),
        mesh.boundaries.zmin.clone(),
        mesh.boundaries.zmax.clone(),
    ];

    // SPEC-LIT §31.1: a cyclic slot gets `cyclic` from `set_cyclic_axis`
    // below, not from a `patches[]` rule - `PatchPresetKind` has no `cyclic`
    // variant to resolve to, and a cyclic patch does not need one written.
    let cyclic_slots = cyclic_slot_set(mesh, &names)?;

    for (slot, name) in names.iter().enumerate() {
        block.patch_name[slot] = name.clone();
        if cyclic_slots.contains(&slot) {
            continue;
        }
        let rule = resolve_patch_rule(patches, name)?;
        block.patch_type[slot] = patch_class(rule.kind).to_string();

        // SPEC-LIT §34.1: `empty` is legal only across a single cell - this
        // is already `blockgen`'s own rule for its canned cases (see the
        // "single cell in that direction" check in `case_block_spec`); the
        // JSONC reader must not let a case say `empty` on a slot the mesh
        // builder would then treat as a real, multi-cell boundary.
        if rule.kind == PatchPresetKind::Empty {
            let axis = slot / 2;
            let n = mesh.cells[axis];
            if n != 1 {
                return Err(Error::Config(format!(
                    "mesh.boundaries.{}: patch \"{name}\" is \"empty\" but its axis \
                     ({}) has {n} cell(s), not 1 - an empty patch is only legal across \
                     a single cell",
                    SLOT_NAMES[slot],
                    ["x", "y", "z"][axis],
                )));
            }
        }
    }

    // SPEC-LIT §34.2: every pair is wired up now - `BlockSpec.cyclic` is a
    // list, and `set_cyclic_axis` itself refuses a repeated axis ("an axis
    // may appear in at most one pair"). The §31.1 "exactly one cyclic pair"
    // refusal that used to live here is gone: it was `BlockSpec`'s own
    // limitation, not a policy this reader should still enforce.
    for pair in &mesh.cyclic {
        if pair.transform != "translate" {
            unsupported::<()>(
                "mesh.cyclic[].transform",
                &pair.transform,
                &["translate"],
                "translate",
                (),
            )?;
        }

        let axis = cyclic_axis_of(&names, pair)?;
        block.set_cyclic_axis(axis).map_err(|e| Error::Config(e.to_string()))?;

        // Point 2: a cyclic patch may not also be named by a `patches[]`
        // rule - including an `empty`/`symmetry` constraint rule (§34.2:
        // "a pair and a constraint patch on the same slot is a §13.4 error
        // naming both, because `empty` and `cyclic` are contradictory
        // statements about the same faces"). This is really "no rule may
        // match this name", with one exception: the mandatory catch-all
        // (`resolve_patch_rule`'s own error names the canonical spelling,
        // `".*"`) every OTHER case is expected to end with, which says
        // nothing about THIS patch in particular and is not a contradiction
        // of the pairing.
        for name in [&pair.a, &pair.b] {
            if let Some(rule) = patches.iter().find(|r| {
                r.pattern != ".*"
                    && Regex::new(&r.pattern).map(|re| re.is_match(name)).unwrap_or(false)
            }) {
                return Err(Error::Config(format!(
                    "mesh.cyclic: patch '{name}' is paired with '{}' but is ALSO named by \
                     a patches[] rule (\"match\": \"{}\", \"kind\": \"{:?}\") - a cyclic \
                     patch gets `cyclic` on every field automatically and cannot also \
                     carry a wall/inlet/open/empty/symmetry rule",
                    if name == &pair.a { &pair.b } else { &pair.a },
                    rule.pattern,
                    rule.kind,
                )));
            }
        }
    }
    // NOTE: `mesh_patch_names` (below) still hands a cyclic patch's name to
    // `resolve_patch_rule` for every FIELD's own boundary condition (`U`,
    // `p`, `T`, the turbulence closure, ...) - it will match the mandatory
    // catch-all, since the check just above refuses anything more specific,
    // and so, e.g., `U`'s lowered spec for a cyclic patch reads whatever the
    // catch-all's preset says (`noSlip`, `zeroGradient`, ...), not `cyclic`.
    // That is deliberate rather than an oversight: `field_setup.rs`'s
    // `topology_override` (its own comment: "what the mesh insists on,
    // regardless of what the field file says") forces `BcKind::Cyclic` on
    // every face of a `PatchKind::Cyclic` patch at the point a field is
    // actually built, whatever a lowered `PatchFieldSpec` or an OpenFOAM
    // field file happened to say - the exact mechanism `blockgen`'s own
    // `field.rs::kinds_from_patches` doc comment names ("the mesh has the
    // last word on empty and cyclic"). Special-casing all seven per-field
    // loops below to write `cyclic` explicitly would only change what a
    // round-tripped field FILE looks like, never what the solver does with
    // it.

    // Only one region reaches `BlockSpec::window` - it has one slot. Every
    // region is still resolved and returned in `windows`, so a case with more
    // than one is a §13.4 substitution (keep the first, warn or refuse) and
    // not a silent truncation.
    let mut windows = Vec::with_capacity(mesh.regions.len());
    for region in &mesh.regions {
        let slot = slot_of(&region.on)?;
        let JsonShape::Box { min, max } = &region.shape;
        let (fast, slow) = tangential_axes(slot);
        let axis_nodes = [
            crate::blockgen::graded_nodes(&block.x),
            crate::blockgen::graded_nodes(&block.y),
            crate::blockgen::graded_nodes(&block.z),
        ];
        let (lo0, hi0) = cell_range_from_bounds(&axis_nodes[fast], min[fast] as Scalar, max[fast] as Scalar);
        let (lo1, hi1) = cell_range_from_bounds(&axis_nodes[slow], min[slow] as Scalar, max[slow] as Scalar);

        let rule = resolve_patch_rule(patches, &region.name)?;
        let window = PatchWindow {
            slot,
            lo: [lo0, lo1],
            hi: [hi0, hi1],
            name: region.name.clone(),
            type_name: patch_class(rule.kind).to_string(),
        };
        windows.push(WindowRegionSpec { name: region.name.clone(), on: region.on.clone(), window });
    }

    // One region per SLOT, generalised from the single region this shipped
    // with: a compartment case needs a supply window in the floor and a
    // doorway window in a wall. Two regions on the SAME slot are refused, by
    // `blockgen::boundary_patches` and by name, because a slot split three
    // ways cannot be written as contiguous startFace/nFaces runs.
    block.windows = windows.iter().map(|w| w.window.clone()).collect();

    Ok((block, windows))
}

/// SPEC-LIT 119.3's lowering: `mesh.wedge` onto
/// [`crate::blockgen::WedgeSpec`] - `r` the block's x axis (after grading),
/// `z` the block's z axis, the angle verbatim, and the four remaining patch
/// classes in the order `xmin`, `xmax`, `zmin`, `zmax`, where a z cyclic
/// pair gives `"cyclic"` on both (119.0's own `zmin`/`zmax` pair). `None`
/// for every case without `mesh.wedge`. [`validate_wedge_rules`] has
/// already refused everything this cannot express.
fn wedge_spec_of(
    mesh: &JsonMesh,
    block: &BlockSpec,
    patches: &[JsonPatchRule],
) -> Result<Option<crate::blockgen::WedgeSpec>> {
    let Some(w) = &mesh.wedge else { return Ok(None) };
    let names = [
        mesh.boundaries.xmin.clone(),
        mesh.boundaries.xmax.clone(),
        mesh.boundaries.ymin.clone(),
        mesh.boundaries.ymax.clone(),
        mesh.boundaries.zmin.clone(),
        mesh.boundaries.zmax.clone(),
    ];
    let cyclic_slots = cyclic_slot_set(mesh, &names)?;
    let class = |slot: usize| -> Result<String> {
        if cyclic_slots.contains(&slot) {
            return Ok("cyclic".to_string());
        }
        Ok(patch_class(resolve_patch_rule(patches, &names[slot])?.kind).to_string())
    };
    Ok(Some(crate::blockgen::WedgeSpec {
        r: block.x.clone(),
        z: block.z.clone(),
        theta_deg: w.angle,
        patch_type: [class(0)?, class(1)?, class(4)?, class(5)?],
    }))
}

/// SPEC-LIT 157.3: `mesh.sector`, lowered onto the 157.3 `SectorSpec`
/// (`None` for every case without it) - and the block's refusal list,
/// checked BEFORE any mesh is built, every entry an `Error::Config` naming
/// the JSON path and the section. A case without `mesh.sector` lowers
/// exactly as before.
fn sector_spec_of(
    mesh: &JsonMesh,
    patches: &[JsonPatchRule],
) -> Result<Option<crate::dust::gatemesh::SectorSpec>> {
    let Some(s) = &mesh.sector else { return Ok(None) };
    let refused = |path: &str, detail: String| {
        Error::Config(format!("{path}: {detail} (SPEC-LIT 157.3)"))
    };
    if mesh.bounds.min != [0.0, 0.0, 0.0] {
        return Err(refused(
            "mesh.bounds.min",
            format!("must be [0, 0, 0] - the apex IS the origin, got {:?}", mesh.bounds.min),
        ));
    }
    if mesh.bounds.max[1] != 0.0 || mesh.bounds.max[2] != 0.0 {
        return Err(refused(
            "mesh.bounds.max",
            format!(
                "max[1] = {} and max[2] = {} must both be 0 - the radius is the x axis \
                 alone, and a second statement of the extent could only disagree",
                mesh.bounds.max[1], mesh.bounds.max[2]
            ),
        ));
    }
    if !(s.fine_radius.is_finite() && s.fine_radius > 0.0) {
        return Err(refused(
            "mesh.sector.fineRadius",
            format!("{} - must be finite and > 0", s.fine_radius),
        ));
    }
    if !(mesh.bounds.max[0].is_finite() && mesh.bounds.max[0] > s.fine_radius) {
        return Err(refused(
            "mesh.bounds.max[0]",
            format!(
                "{} - must be finite and > mesh.sector.fineRadius = {}",
                mesh.bounds.max[0], s.fine_radius
            ),
        ));
    }
    if mesh.cells[0] == 0 || mesh.cells[1] != 1 || mesh.cells[2] != 1 {
        return Err(refused(
            "mesh.cells",
            format!(
                "[{}, {}, {}] - a sector is one cell across y and z, and cells[0] is \
                 the uniform radial count (>= 1)",
                mesh.cells[0], mesh.cells[1], mesh.cells[2]
            ),
        ));
    }
    if !(s.growth.is_finite() && (1.0..=1.2).contains(&s.growth)) {
        return Err(refused(
            "mesh.sector.growth",
            format!("{} - must be finite and in [1, 1.2]", s.growth),
        ));
    }
    if !(s.angle.is_finite() && s.angle > 0.0 && s.angle <= 90.0) {
        return Err(refused(
            "mesh.sector.angle",
            format!(
                "{} - the FULL angle in degrees must be finite and in (0, 90]",
                s.angle
            ),
        ));
    }
    if mesh.wedge.is_some() {
        return Err(refused(
            "mesh.wedge",
            "stated beside mesh.sector - a case is one mesh, and these are two \
             different meshes"
                .to_string(),
        ));
    }
    if !mesh.regions.is_empty() {
        return Err(refused(
            "mesh.regions",
            format!(
                "{} region(s) beside mesh.sector - a sector carries no region windows",
                mesh.regions.len()
            ),
        ));
    }
    if !mesh.cyclic.is_empty() {
        return Err(refused(
            "mesh.cyclic",
            format!(
                "{} pair(s) beside mesh.sector - a sector carries no cyclic pair",
                mesh.cyclic.len()
            ),
        ));
    }
    if mesh.grading.is_some() {
        return Err(refused(
            "mesh.grading",
            "stated beside mesh.sector - the radial grading IS mesh.sector's \
             fineRadius and growth, there is nothing else to state"
                .to_string(),
        ));
    }
    let names = [
        mesh.boundaries.xmin.clone(),
        mesh.boundaries.xmax.clone(),
        mesh.boundaries.ymin.clone(),
        mesh.boundaries.ymax.clone(),
        mesh.boundaries.zmin.clone(),
        mesh.boundaries.zmax.clone(),
    ];
    let class = |slot: usize| -> Result<String> {
        Ok(patch_class(resolve_patch_rule(patches, &names[slot])?.kind).to_string())
    };
    Ok(Some(crate::dust::gatemesh::SectorSpec {
        radius: mesh.bounds.max[0],
        fine_radius: s.fine_radius,
        n_fine: mesh.cells[0] as usize,
        growth: s.growth,
        angle_deg: s.angle,
        // The sector's five patches are the case's OWN slots 1..5: xmax is
        // the outer square, ymin/ymax/zmin/zmax the sides; `xmin` stands for
        // the apex, which has no faces at all.
        patch_name: [
            names[1].clone(),
            names[2].clone(),
            names[3].clone(),
            names[4].clone(),
            names[5].clone(),
        ],
        patch_type: [class(1)?, class(2)?, class(3)?, class(4)?, class(5)?],
    }))
}

/// A `mesh.*` refusal of SPEC-LIT §158.10, naming its key.
fn mesh_kind_refused(key: &str, detail: String) -> Error {
    Error::Config(format!("{key}: {detail} (SPEC-LIT §158.10)"))
}

/// SPEC-LIT §158.10: the case's `mesh.kind`, checked BEFORE `sector_spec_of`
/// or `build_block` runs. `Ok(None)` for a cartesian case that states its
/// `bounds`, `cells` and `boundaries` (and no `path`) - it then lowers exactly
/// as before. For `"polymesh"` the polyMesh `mesh.path` names is read ONCE,
/// every patch's type string is set from the case's rule for its name
/// (`patch_class`), and the raw mesh comes back; everything a polyMesh cannot
/// take from a case is refused here by key.
fn polymesh_of(case: &JsonCase) -> Result<Option<crate::io::polymesh::PolyMeshRaw>> {
    let mesh = &case.mesh;
    match mesh.kind {
        MeshKind::Cartesian => {
            if mesh.bounds.is_unset() {
                return Err(mesh_kind_refused(
                    "mesh.bounds",
                    "required with mesh.kind \"cartesian\"".to_string(),
                ));
            }
            if cells_unset(&mesh.cells) {
                return Err(mesh_kind_refused(
                    "mesh.cells",
                    "required with mesh.kind \"cartesian\"".to_string(),
                ));
            }
            if mesh.boundaries.is_unset() {
                return Err(mesh_kind_refused(
                    "mesh.boundaries",
                    "required with mesh.kind \"cartesian\"".to_string(),
                ));
            }
            if let Some(p) = &mesh.path {
                return Err(mesh_kind_refused(
                    "mesh.path",
                    format!(
                        "\"{p}\" names a polyMesh, which is read only with mesh.kind \
                         \"polymesh\" - a cartesian case builds its own mesh"
                    ),
                ));
            }
            Ok(None)
        }
        MeshKind::Polymesh => {
            let stated = |key: &str| {
                mesh_kind_refused(
                    key,
                    "stated beside mesh.kind \"polymesh\" - the mesh is the polyMesh \
                     mesh.path names, with its own geometry, cells and patches"
                        .to_string(),
                )
            };
            if !mesh.bounds.is_unset() {
                return Err(stated("mesh.bounds"));
            }
            if !cells_unset(&mesh.cells) {
                return Err(stated("mesh.cells"));
            }
            if !mesh.boundaries.is_unset() {
                return Err(stated("mesh.boundaries"));
            }
            if !mesh.regions.is_empty() {
                return Err(stated("mesh.regions"));
            }
            if mesh.grading.is_some() {
                return Err(stated("mesh.grading"));
            }
            if !mesh.cyclic.is_empty() {
                return Err(stated("mesh.cyclic"));
            }
            if mesh.wedge.is_some() {
                return Err(stated("mesh.wedge"));
            }
            if mesh.sector.is_some() {
                return Err(stated("mesh.sector"));
            }
            if case.motion.is_some() {
                return Err(mesh_kind_refused(
                    "motion",
                    "a moving mesh beside mesh.kind \"polymesh\" is refused - the motion \
                     path moves a block mesh's points"
                        .to_string(),
                ));
            }
            let Some(stated_path) = &mesh.path else {
                return Err(mesh_kind_refused(
                    "mesh.path",
                    "required with mesh.kind \"polymesh\"".to_string(),
                ));
            };
            let given = Path::new(stated_path);
            let dir = match (&case.base_dir, given.is_absolute()) {
                (Some(base), false) => base.join(given),
                _ => given.to_path_buf(),
            };
            let mut raw = crate::io::polymesh::read_poly_mesh(&dir).map_err(|e| {
                mesh_kind_refused("mesh.path", format!("{}: {e}", dir.display()))
            })?;
            validate_constraint_rules(&case.patches)?;
            for p in &mut raw.patches {
                if p.nbr_patch.is_some()
                    || p.kind == crate::mesh::PatchKind::Cyclic
                    || p.type_name.starts_with("cyclic")
                {
                    return Err(mesh_kind_refused(
                        "mesh.path",
                        format!(
                            "{}: patch \"{}\" is cyclic in the file - no `patches` rule \
                             can say cyclic, so a cyclic polyMesh is not read",
                            dir.display(),
                            p.name
                        ),
                    ));
                }
                let rule = resolve_patch_rule(&case.patches, &p.name)?;
                if rule.kind == PatchPresetKind::Wedge {
                    return Err(mesh_kind_refused(
                        "patches",
                        format!(
                            "rule \"{}\" has kind \"wedge\" and governs polyMesh patch \
                             \"{}\" - a wedge rule is for mesh.wedge's mesh, and a \
                             polyMesh has no wedge sides to state",
                            rule.pattern, p.name
                        ),
                    ));
                }
                p.type_name = patch_class(rule.kind).to_string();
                p.kind = crate::mesh::PatchKind::from_type(&p.type_name);
            }
            Ok(Some(raw))
        }
    }
}

// ------------------------------------------------------------ cyclic pairs

/// Which axis (0=x, 1=y, 2=z) `pair` names, given the six `mesh.boundaries`
/// values in `-x +x -y +y -z +z` order: `a` and `b` must be two of those six
/// names, and must be the two OPPOSITE slots of one axis, in either order.
fn cyclic_axis_of(names: &[String; 6], pair: &JsonCyclicPair) -> Result<usize> {
    let find = |name: &str| -> Result<usize> {
        names.iter().position(|n| n == name).ok_or_else(|| {
            Error::Config(format!(
                "mesh.cyclic: '{name}' is not one of the six mesh.boundaries values ({})",
                names.join(", ")
            ))
        })
    };
    let (sa, sb) = (find(&pair.a)?, find(&pair.b)?);
    let axis = sa / 2;
    if sa == sb || sb / 2 != axis {
        return Err(Error::Config(format!(
            "mesh.cyclic: '{}' and '{}' are not the two opposite faces of one axis - \
             a cyclic pair has to be xmin/xmax, ymin/ymax or zmin/zmax",
            pair.a, pair.b
        )));
    }
    Ok(axis)
}

/// The boundary slots `mesh.cyclic` claims, as a set - empty when there are
/// no cyclic pairs (SPEC-LIT §34.2 generalises this from at most one pair to
/// any number). "An axis may appear in at most one pair" is enforced here,
/// naming the axis, before any pair reaches [`BlockSpec::set_cyclic_axis`]
/// (which would also catch it, but with a `BlockSpec`-flavoured message
/// rather than one that names the JSON setting). "A patch may appear in at
/// most one pair" is the SAME constraint once pairing is axis-based: each
/// axis's two slots belong to no other axis, so two pairs can only ever
/// collide by naming the same axis.
fn cyclic_slot_set(mesh: &JsonMesh, names: &[String; 6]) -> Result<BTreeSet<usize>> {
    const AXIS_NAMES: [&str; 3] = ["x", "y", "z"];
    let mut slots = BTreeSet::new();
    let mut axis_owner: BTreeMap<usize, &JsonCyclicPair> = BTreeMap::new();

    for pair in &mesh.cyclic {
        let axis = cyclic_axis_of(names, pair)?;
        if let Some(prev) = axis_owner.insert(axis, pair) {
            return Err(Error::Config(format!(
                "mesh.cyclic: axis {} is claimed by two pairs - '{}'/'{}' and '{}'/'{}' \
                 - an axis may appear in at most one cyclic pair",
                AXIS_NAMES[axis], prev.a, prev.b, pair.a, pair.b,
            )));
        }
        slots.insert(2 * axis);
        slots.insert(2 * axis + 1);
    }
    Ok(slots)
}

// ------------------------------------------------------------ patch rules

/// Which rule of an ORDERED `patches`-shaped array governs `name`: the first
/// whose `match` (a POSIX ERE, anchored at both ends -
/// `crate::io::regex::Regex`) matches, in FILE order. This is the mechanism
/// `docs/05-io-redesign.md` section 4.1 point 1 asks for in place of a JSON
/// object's unordered keys.
pub fn resolve_patch_rule<'a>(rules: &'a [JsonPatchRule], name: &str) -> Result<&'a JsonPatchRule> {
    for rule in rules {
        let re = Regex::new(&rule.pattern).map_err(Error::Config)?;
        if re.is_match(name) {
            return Ok(rule);
        }
    }
    Err(Error::Config(format!(
        "patches: no rule matches boundary patch \"{name}\" - every case should \
         end with a catch-all, e.g. {{ \"match\": \".*\", \"kind\": \"wall\" }}"
    )))
}

fn spec(type_name: &str) -> PatchFieldSpec {
    PatchFieldSpec { type_name: type_name.to_string(), ..PatchFieldSpec::default() }
}

fn to_vec3(v: [f64; 3]) -> Vec3 {
    Vec3::new(v[0] as Scalar, v[1] as Scalar, v[2] as Scalar)
}

/// The `extra` entries SPEC-LIT §120.1's `fixedProfile` lowers to:
/// `direction`, `origin` and `profile` as form 3's inline `table` - the
/// text `patch_entries` hands `F1::parse` and `f1_profile_argument` from a
/// dictionary file, so the JSONC and dictionary routes give the reader the
/// same text. Numbers are printed with `{}`, Rust's shortest round trip.
fn fixed_profile_entries(direction: &[f64; 3], origin: f64) -> BTreeMap<String, String> {
    let mut extra = BTreeMap::new();
    extra.insert(
        "direction".to_string(),
        format!("({} {} {})", direction[0], direction[1], direction[2]),
    );
    extra.insert("origin".to_string(), format!("{origin}"));
    extra
}

/// A scalar `fixedProfile` as a [`PatchFieldSpec`] - after
/// [`check_fixed_profile_scalar`] (the species route's too) has passed it.
pub(crate) fn scalar_fixed_profile_spec(
    direction: &[f64; 3],
    origin: f64,
    profile: &[[f64; 2]],
) -> PatchFieldSpec {
    let mut s = spec("fixedProfile");
    s.extra = fixed_profile_entries(direction, origin);
    let points = profile
        .iter()
        .map(|p| format!("({} {})", p[0], p[1]))
        .collect::<Vec<_>>()
        .join(" ");
    s.extra.insert("profile".to_string(), format!("table ({points})"));
    s
}

/// A vector `fixedProfile` as a [`PatchFieldSpec`] - one point is `(s (x y z))`.
fn vector_fixed_profile_spec(
    direction: &[f64; 3],
    origin: f64,
    profile: &[(f64, [f64; 3])],
) -> PatchFieldSpec {
    let mut s = spec("fixedProfile");
    s.extra = fixed_profile_entries(direction, origin);
    let points = profile
        .iter()
        .map(|p| format!("({} ({} {} {}))", p.0, p.1[0], p.1[1], p.1[2]))
        .collect::<Vec<_>>()
        .join(" ");
    s.extra.insert("profile".to_string(), format!("table ({points})"));
    s
}

fn scalar_bc_spec(bc: &ScalarBc) -> PatchFieldSpec {
    match bc {
        ScalarBc::FixedValue { value } => {
            let mut s = spec("fixedValue");
            s.value = vec![*value as Scalar];
            s
        }
        ScalarBc::InletOutlet { inlet_value } => {
            let mut s = spec("inletOutlet");
            s.inlet_value = vec![*inlet_value as Scalar];
            s.value = vec![*inlet_value as Scalar];
            s
        }
        ScalarBc::ZeroGradient {} => spec("zeroGradient"),
        ScalarBc::ThermalWallFunction { value } => {
            let mut s = spec("thermalWallFunction");
            s.value = vec![*value as Scalar];
            s
        }
        ScalarBc::FixedFluxTemperature { q } => {
            let mut s = spec("fixedFluxTemperature");
            s.extra.insert("q".to_string(), q.to_string());
            s
        }
        ScalarBc::FixedProfile { direction, origin, profile } => {
            scalar_fixed_profile_spec(direction, *origin, profile)
        }
    }
}

fn vector_bc_spec(bc: &VectorBc) -> PatchFieldSpec {
    match bc {
        VectorBc::FixedValue { value } => {
            let mut s = spec("fixedValue");
            s.value_v = vec![to_vec3(*value)];
            s
        }
        VectorBc::InletOutlet { inlet_value } => {
            let mut s = spec("inletOutlet");
            s.inlet_value_v = vec![to_vec3(*inlet_value)];
            s.value_v = vec![to_vec3(*inlet_value)];
            s
        }
        VectorBc::ZeroGradient {} => spec("zeroGradient"),
        VectorBc::FixedProfile { direction, origin, profile } => {
            vector_fixed_profile_spec(direction, *origin, profile)
        }
    }
}

/// `U` at one resolved rule: the rule's own `U` if it gave one, otherwise the
/// preset [`crate::blockgen::write_case`]'s `write_initial_fields` gives a
/// wall (`noSlip 0`) or an open boundary (`inletOutlet`, inlet value zero). An
/// `inlet` preset with no `U` has nothing to fall back to - an inlet with no
/// velocity is a case error, not a default - so that is a §13.4-shaped error
/// naming the rule.
fn u_spec_for(rule: &JsonPatchRule) -> Result<PatchFieldSpec> {
    if let Some(s) = freestream_spec(rule, "U")? {
        return Ok(s);
    }
    if let Some(bc) = &rule.u {
        return Ok(vector_bc_spec(bc));
    }
    match rule.kind {
        PatchPresetKind::Wall => {
            let mut s = spec("noSlip");
            s.value_v = vec![Vec3::ZERO];
            Ok(s)
        }
        PatchPresetKind::Open => {
            let mut s = spec("inletOutlet");
            s.inlet_value_v = vec![Vec3::ZERO];
            s.value_v = vec![Vec3::ZERO];
            Ok(s)
        }
        PatchPresetKind::Inlet => Err(Error::Config(format!(
            "patches: rule \"{}\" has kind \"inlet\" but no \"U\" condition; \
             an inlet needs a velocity",
            rule.pattern
        ))),
        // SPEC-LIT §34.1 (and 119.3 for the wedge): `validate_constraint_rules`
        // has already refused a `U` entry on a constraint rule, so this arm is
        // only ever reached with no override - the spec written here is a
        // placeholder in the exact sense `mesh_patch_names`' cyclic-patch
        // comment describes: `field_setup::topology_override` forces
        // `BcKind::Empty`/`Symmetry`/`Wedge` on every face of the matching
        // `PatchKind` regardless of what this spec says, so its `type_name`
        // exists for readability, not effect.
        PatchPresetKind::Empty | PatchPresetKind::Symmetry | PatchPresetKind::Wedge => {
            Ok(spec(patch_class(rule.kind)))
        }
        // Answered by `freestream_spec` above, which errs when the rule has
        // no `freestream`.
        PatchPresetKind::Farfield | PatchPresetKind::SupersonicInlet => {
            unreachable!("freestream_spec answers the compressible presets")
        }
    }
}

/// SPEC-LIT §122.6: `field` (`U`, `p` or `T`) on a `farfield` or
/// `supersonicInlet` rule - `characteristicFarfield` (§126.6) or
/// `fixedValue` (§126.2) at the rule's `freestream`. `None` on every other
/// kind; an error naming the rule when the state is missing.
fn freestream_spec(rule: &JsonPatchRule, field: &str) -> Result<Option<PatchFieldSpec>> {
    let type_name = match rule.kind {
        PatchPresetKind::Farfield => "characteristicFarfield",
        PatchPresetKind::SupersonicInlet => "fixedValue",
        _ => return Ok(None),
    };
    let Some(fs) = &rule.freestream else {
        return Err(Error::Config(format!(
            "patches: rule \"{}\" has kind \"{}\" but no \"freestream\" \
             {{ U, p, T }}; the preset sets U, p and T from it (SPEC-LIT §122.6)",
            rule.pattern,
            freestream_kind_name(rule.kind)
        )));
    };
    let mut s = spec(type_name);
    match field {
        "U" => s.value_v = vec![to_vec3(fs.u)],
        "p" => s.value = vec![fs.p as Scalar],
        "T" => s.value = vec![fs.t as Scalar],
        _ => unreachable!("freestream_spec is called for U, p and T only"),
    }
    Ok(Some(s))
}

/// The JSONC spelling of the two compressible presets, for messages.
fn freestream_kind_name(kind: PatchPresetKind) -> &'static str {
    match kind {
        PatchPresetKind::Farfield => "farfield",
        PatchPresetKind::SupersonicInlet => "supersonicInlet",
        _ => patch_class(kind),
    }
}

/// SPEC-LIT §122.6's refusals, checked before any field is lowered: a
/// `farfield`/`supersonicInlet` rule needs `physics.compressible` and a
/// `freestream` whose `T` and `p + pOperating` give the gas law a state
/// (§122.3), and may not also name `U`, `p` or `T` (the preset decides all
/// three); a `freestream` on any other kind is refused; and a compressible
/// case states `initial.T`.
fn validate_freestream_rules(
    patches: &[JsonPatchRule],
    gas: Option<&crate::compressible::thermo::PerfectGas>,
    initial_t: Option<f64>,
) -> Result<()> {
    if gas.is_some() && initial_t.is_none() {
        return Err(Error::Config(
            "physics.compressible needs initial.T: the gas law has no state without a \
             temperature (SPEC-LIT §122.6)"
                .to_string(),
        ));
    }
    for rule in patches {
        let preset = matches!(
            rule.kind,
            PatchPresetKind::Farfield | PatchPresetKind::SupersonicInlet
        );
        if !preset {
            if rule.freestream.is_some() {
                return Err(Error::Config(format!(
                    "patches: rule \"{}\" sets \"freestream\", which only a \"farfield\" \
                     or \"supersonicInlet\" rule reads (SPEC-LIT §122.6)",
                    rule.pattern
                )));
            }
            continue;
        }
        let kind = freestream_kind_name(rule.kind);
        let Some(g) = gas else {
            return Err(Error::Config(format!(
                "patches: rule \"{}\" has kind \"{kind}\", which needs \
                 physics.compressible (SPEC-LIT §122.6)",
                rule.pattern
            )));
        };
        for (field, set) in [("U", rule.u.is_some()), ("p", rule.p.is_some()), ("T", rule.t.is_some())] {
            if set {
                return Err(Error::Config(format!(
                    "patches: rule \"{}\" has kind \"{kind}\", which sets U, p and T from \
                     its freestream, but also sets \"{field}\"; remove the \"{field}\" \
                     entry (SPEC-LIT §122.6)",
                    rule.pattern
                )));
            }
        }
        let Some(fs) = &rule.freestream else {
            freestream_spec(rule, "U")?;
            continue;
        };
        let p_abs = fs.p + g.p_op;
        let finite = fs.u.iter().all(|v| v.is_finite()) && fs.p.is_finite();
        if !(finite && fs.t.is_finite() && fs.t > 0.0 && p_abs > 0.0) {
            return Err(Error::Config(format!(
                "patches: rule \"{}\" freestream needs a finite U, T above 0 K and \
                 p + pOperating above 0 Pa, got U {:?}, T {}, p + pOperating {p_abs} \
                 (SPEC-LIT §122.3, §122.6)",
                rule.pattern, fs.u, fs.t
            )));
        }
    }
    Ok(())
}

/// `fixedProfile`'s four shape refusals (SPEC-LIT §120.1): a zero or
/// non-finite `direction`, fewer than two points, an `s` not finite and
/// strictly increasing, a non-finite value. `what` names the JSON path and
/// every message names "fixedProfile" and ends with its section. The caller
/// spreads `s` and the values so both variants share the check.
fn refuse_bad_fixed_profile(
    what: &str,
    direction: &[f64; 3],
    s: &[f64],
    mut values: impl Iterator<Item = f64>,
) -> Result<()> {
    let bad = |why: &str| -> Error {
        Error::Config(format!("{what}: fixedProfile {why} (SPEC-LIT §120.1)"))
    };
    if !direction.iter().all(|v| v.is_finite()) || direction.iter().all(|&v| v == 0.0) {
        return Err(bad("needs a finite, non-zero `direction`"));
    }
    if s.len() < 2 {
        return Err(bad("needs at least two `profile` points"));
    }
    if !s.iter().all(|v| v.is_finite()) || s.windows(2).any(|w| w[1] <= w[0]) {
        return Err(bad("needs the `profile`'s s finite and strictly increasing"));
    }
    if !values.all(|v| v.is_finite()) {
        return Err(bad("needs every `profile` value finite"));
    }
    Ok(())
}

/// [`refuse_bad_fixed_profile`] on scalar points - the species route in
/// case_chem uses the same check.
pub(crate) fn check_fixed_profile_scalar(
    what: &str,
    direction: &[f64; 3],
    profile: &[[f64; 2]],
) -> Result<()> {
    let s: Vec<f64> = profile.iter().map(|p| p[0]).collect();
    refuse_bad_fixed_profile(what, direction, &s, profile.iter().map(|p| p[1]))
}

/// [`refuse_bad_fixed_profile`] on vector points - all three components are values.
fn check_fixed_profile_vector(
    what: &str,
    direction: &[f64; 3],
    profile: &[(f64, [f64; 3])],
) -> Result<()> {
    let s: Vec<f64> = profile.iter().map(|p| p.0).collect();
    refuse_bad_fixed_profile(what, direction, &s, profile.iter().flat_map(|p| p.1))
}

/// Checks every rule's `fixedProfile` conditions at lowering, before any
/// field is read - where `validate_freestream_rules` sits.
fn validate_fixed_profile_rules(patches: &[JsonPatchRule]) -> Result<()> {
    for rule in patches {
        if let Some(VectorBc::FixedProfile { direction, profile, .. }) = &rule.u {
            check_fixed_profile_vector(
                &format!("patches: rule \"{}\" U", rule.pattern),
                direction,
                profile,
            )?;
        }
        for (bc, field) in [(&rule.p, "p"), (&rule.t, "T"), (&rule.alpha, "alpha")] {
            if let Some(ScalarBc::FixedProfile { direction, profile, .. }) = bc {
                check_fixed_profile_scalar(
                    &format!("patches: rule \"{}\" {field}", rule.pattern),
                    direction,
                    profile,
                )?;
            }
        }
    }
    Ok(())
}

/// `p` at one resolved rule: the rule's own `p` if given, otherwise
/// `zeroGradient` - the preset every kind gets in
/// `crate::blockgen::write_case`'s `write_initial_fields` unless the case
/// names the one Dirichlet face itself (the plume's `outlet`, here `open`
/// patches carrying an explicit `p`).
fn p_spec_for(rule: &JsonPatchRule) -> PatchFieldSpec {
    // SPEC-LIT 119.3: a `wedge` rule's p entry is the same placeholder its
    // U one is - `validate_constraint_rules` has refused an explicit p, and
    // `field_setup::topology_override` forces the mesh's own `BcKind::Wedge`
    // on the patch's faces regardless of what this says.
    if rule.kind == PatchPresetKind::Wedge {
        return spec(patch_class(rule.kind));
    }
    // SPEC-LIT §122.6: `validate_freestream_rules` has already required the
    // `freestream` of a `farfield`/`supersonicInlet` rule, so `Err` cannot
    // happen here; were it to, `zeroGradient` below is not reached silently
    // because `u_spec_for` on the same rule returns that error first.
    if let Ok(Some(s)) = freestream_spec(rule, "p") {
        return s;
    }
    match &rule.p {
        Some(bc) => scalar_bc_spec(bc),
        None => spec("zeroGradient"),
    }
}

/// `T` at one resolved rule: the rule's own `T` if given; otherwise a wall
/// gets the effective `wallTreatment`'s thermal completion - SPEC-LIT §29.3:
/// `thermalWallFunction` for every row except `lowRe`, which is `zeroGradient`
/// (adiabatic, matching `write_initial_fields`'s floor and ceiling; `lowRe`
/// "pins the molecular resistance the resolved mesh already provides", which
/// on a mesh with no wall function at all IS the adiabatic default) - and an
/// `open` boundary is `inletOutlet` at `ambient` (the initial/ambient
/// temperature the case as a whole gave). An `inlet` preset with no `T` has no
/// honest ambient to fall back to when the case IS solving a temperature
/// equation, so that is an error naming the rule - same reasoning as
/// [`u_spec_for`]'s inlet-with-no-`U`.
fn t_spec_for(
    rule: &JsonPatchRule,
    ambient: Scalar,
    wall_treatment: crate::io::case::WallTreatment,
) -> Result<PatchFieldSpec> {
    if let Some(s) = freestream_spec(rule, "T")? {
        return Ok(s);
    }
    if let Some(bc) = &rule.t {
        return Ok(scalar_bc_spec(bc));
    }
    match rule.kind {
        PatchPresetKind::Wall => Ok(spec(wall_treatment.thermal_type().unwrap_or("zeroGradient"))),
        PatchPresetKind::Open => {
            let mut s = spec("inletOutlet");
            s.inlet_value = vec![ambient];
            s.value = vec![ambient];
            Ok(s)
        }
        PatchPresetKind::Inlet => Err(Error::Config(format!(
            "patches: rule \"{}\" has kind \"inlet\" but no \"T\" condition, \
             and this case solves a temperature equation (initial.T is given)",
            rule.pattern
        ))),
        // See `u_spec_for`'s matching arm: a placeholder, overridden by the
        // mesh's own topology at field-build time regardless.
        PatchPresetKind::Empty | PatchPresetKind::Symmetry | PatchPresetKind::Wedge => {
            Ok(spec(patch_class(rule.kind)))
        }
        // Answered by `freestream_spec` above, which errs when the rule has
        // no `freestream`.
        PatchPresetKind::Farfield | PatchPresetKind::SupersonicInlet => {
            unreachable!("freestream_spec answers the compressible presets")
        }
    }
}

/// `alpha.<phase1>` at one resolved rule (SPEC-LIT 20.12): the rule's own
/// `alpha` if given; otherwise `zeroGradient` on a wall (the ninety-degree
/// contact angle of SPEC-LIT 20.4) and `inletOutlet` at 0 on an `open`
/// boundary, so only phase 2 is drawn back in. An `inlet` states which phase
/// enters, so one without `alpha` is an error naming the rule.
fn alpha_spec_for(rule: &JsonPatchRule) -> Result<PatchFieldSpec> {
    let refuse = |why: &str| {
        Err(Error::Config(format!("patches[\"{}\"].alpha: {why} (SPEC-LIT 20.12)", rule.pattern)))
    };
    match &rule.alpha {
        Some(ScalarBc::ThermalWallFunction { .. } | ScalarBc::FixedFluxTemperature { .. }) => {
            return refuse("a temperature condition on a phase fraction; use fixedValue, inletOutlet, zeroGradient or fixedProfile");
        }
        Some(bc) => return Ok(scalar_bc_spec(bc)),
        None => {}
    }
    match rule.kind {
        PatchPresetKind::Wall => Ok(spec("zeroGradient")),
        PatchPresetKind::Open => Ok(scalar_bc_spec(&ScalarBc::InletOutlet { inlet_value: 0.0 })),
        PatchPresetKind::Inlet => {
            refuse("missing; the rule's kind is \"inlet\", and an inlet must say which phase enters")
        }
        // As in `u_spec_for`: a placeholder the mesh's topology overrides.
        PatchPresetKind::Empty | PatchPresetKind::Symmetry | PatchPresetKind::Wedge => {
            Ok(spec(patch_class(rule.kind)))
        }
        PatchPresetKind::Farfield | PatchPresetKind::SupersonicInlet => {
            refuse("the compressible presets state no phase fraction")
        }
    }
}

/// SPEC-LIT 20.12: a phase fraction needs a `vof` block, and a `vof` block
/// its initial one; every stated fraction is in [0, 1].
fn validate_alpha_keys(case: &JsonCase) -> Result<()> {
    let refuse = |key: String, why: &str| Err(Error::Config(format!("{key}: {why} (SPEC-LIT 20.12)")));
    let regions = case.initial.regions.iter().enumerate();
    if case.vof.is_none() {
        let why = "a phase fraction in a case without a vof block, which no equation would read";
        if case.initial.alpha.is_some() {
            return refuse("initial.alpha".into(), why);
        }
        if let Some(r) = case.patches.iter().find(|r| r.alpha.is_some()) {
            return refuse(format!("patches[\"{}\"].alpha", r.pattern), why);
        }
        if let Some((i, _)) = regions.clone().find(|(_, r)| r.alpha.is_some()) {
            return refuse(format!("initial.regions[{i}].alpha"), why);
        }
        return Ok(());
    }
    let Some(a) = case.initial.alpha else {
        return refuse("initial.alpha".into(), "missing; a case with a vof block starts from a stated phase fraction");
    };
    let bad = |a: f64| !(0.0..=1.0).contains(&a);
    if bad(a) {
        return refuse("initial.alpha".into(), &format!("{a} is not a phase fraction in [0, 1]"));
    }
    for (i, r) in regions {
        if let Some(a) = r.alpha.filter(|a| bad(*a)) {
            return refuse(format!("initial.regions[{i}].alpha"), &format!("{a} is not a phase fraction in [0, 1]"));
        }
    }
    for r in &case.patches {
        let stated: Vec<f64> = match &r.alpha {
            Some(ScalarBc::FixedValue { value }) => vec![*value],
            Some(ScalarBc::InletOutlet { inlet_value }) => vec![*inlet_value],
            Some(ScalarBc::FixedProfile { profile, .. }) => profile.iter().map(|p| p[1]).collect(),
            _ => continue,
        };
        if let Some(a) = stated.into_iter().find(|a| bad(*a)) {
            return refuse(format!("patches[\"{}\"].alpha", r.pattern), &format!("{a} is not a phase fraction in [0, 1]"));
        }
    }
    Ok(())
}

fn turb_bc_spec(bc: &TurbBc) -> PatchFieldSpec {
    match bc {
        TurbBc::FixedValue { value } => {
            let mut s = spec("fixedValue");
            s.value = vec![*value as Scalar];
            s
        }
        TurbBc::ZeroGradient {} => spec("zeroGradient"),
        TurbBc::Calculated { value } => {
            let mut s = spec("calculated");
            s.value = vec![*value as Scalar];
            s
        }
        TurbBc::KqRWallFunction { value } => {
            let mut s = spec("kqRWallFunction");
            s.value = vec![*value as Scalar];
            s
        }
        TurbBc::EpsilonWallFunction { value } => {
            let mut s = spec("epsilonWallFunction");
            s.value = vec![*value as Scalar];
            s
        }
        TurbBc::OmegaWallFunction { value } => {
            let mut s = spec("omegaWallFunction");
            s.value = vec![*value as Scalar];
            s
        }
        TurbBc::NutkWallFunction { value } => {
            let mut s = spec("nutkWallFunction");
            s.value = vec![*value as Scalar];
            s
        }
        TurbBc::NutUWallFunction { value } => {
            let mut s = spec("nutUWallFunction");
            s.value = vec![*value as Scalar];
            s
        }
        TurbBc::NutLowReWallFunction { value } => {
            let mut s = spec("nutLowReWallFunction");
            s.value = vec![*value as Scalar];
            s
        }
        TurbBc::KLowReWallFunction { value } => {
            let mut s = spec("kLowReWallFunction");
            s.value = vec![*value as Scalar];
            s
        }
        TurbBc::WernerWengleWallFunction { value } => {
            let mut s = spec("wernerWengleWallFunction");
            s.value = vec![*value as Scalar];
            s
        }
    }
}

/// The `wallTreatment` preset row's entry for one turbulence field on a wall
/// patch - SPEC-LIT §29.1's table, expanded to a [`PatchFieldSpec`] the same
/// shape [`turb_bc_spec`] produces for an explicit one. `nut` under `rough`
/// carries `Ks`/`Cs` as [`PatchFieldSpec::extra`] entries, read the same way
/// an OpenFOAM `nutkRoughWallFunction` patch's would be
/// (`crate::field_setup::NutRoughness::from_case`).
fn wall_preset_bc_spec(
    treatment: crate::io::case::WallTreatment,
    roughness: Option<crate::io::case::Roughness>,
    field_name: &str,
) -> PatchFieldSpec {
    use crate::io::case::WallTreatment;

    let type_name = match field_name {
        "nut" => treatment.nut_type(),
        "k" => treatment.k_type(),
        "epsilon" => treatment.epsilon_type(),
        "omega" => treatment.omega_type(),
        // T20-TRB-02a D3: nu~ = 0 at a no-slip wall whatever the treatment
        // (Spalart & Allmaras 1994, SPEC-LIT §56.7 - SA has no wall
        // function on nu~), the row `blockgen::write_case` writes.
        "nuTilda" => {
            let mut s = spec("fixedValue");
            s.value = vec![0.0 as Scalar];
            return s;
        }
        // Zero normal flux at the wall for both (Langtry & Menter 2009).
        "gamma" | "ReThetat" => "zeroGradient",
        _ => "zeroGradient",
    };
    let mut s = spec(type_name);
    if field_name == "nut" && treatment == WallTreatment::Rough {
        if let Some(r) = roughness {
            s.extra.insert("Ks".to_string(), r.ks.to_string());
            s.extra.insert("Cs".to_string(), r.cs.to_string());
        }
    }
    s
}

/// `k`/`epsilon`/`omega`/`nut`/`nuTilda`/`gamma`/`ReThetat` at one resolved
/// rule - SPEC-LIT §29.1's three
/// routes, precedence most-specific-wins: the rule's own field-specific
/// [`TurbBc`] if it has one; otherwise, on a `wall`-kind patch, the
/// `wallTreatment` preset row (the rule's own `treatment` override if it has
/// one, else `case_default`, the case-level `turbulence.wallTreatment`).
/// A non-wall patch with neither is an error naming the rule - there is no
/// honest default for an inlet or open boundary's own turbulence quantity,
/// unlike a wall's (SPEC-LIT §29.1 exists precisely to give walls one).
///
/// `turbulence_kind`/`model_name` are only for SPEC-LIT §32's second
/// finding, via [`crate::io::case::validate_low_re_wall_treatment`]: `None`
/// (an LES case - its own `lowRe` row is always valid, checked separately by
/// `les_nut_type`) skips that check entirely.
fn turb_field_spec(
    case_default: WallTreatmentKind,
    rule: &JsonPatchRule,
    field_name: &str,
    turbulence_kind: Option<TurbulenceKind>,
    model_name: Option<&str>,
) -> Result<PatchFieldSpec> {
    let opt = match field_name {
        "k" => &rule.k,
        "epsilon" => &rule.epsilon,
        "omega" => &rule.omega,
        "nut" => &rule.nut,
        "nuTilda" => &rule.nu_tilda,
        "gamma" => &rule.gamma,
        "ReThetat" => &rule.re_thetat,
        _ => unreachable!(
            "turb_field_spec only called with k/epsilon/omega/nut/nuTilda/gamma/ReThetat"
        ),
    };
    if let Some(bc) = opt {
        return Ok(turb_bc_spec(bc));
    }
    // SPEC-LIT §34.1 (and 119.3 for the wedge): a constraint patch needs no
    // per-field condition and no wall-treatment expansion - it is not a
    // wall, and `validate_constraint_rules` has already refused an explicit
    // one here, so this is a placeholder overridden by the mesh's own
    // topology at field-build time, same as `u_spec_for`'s matching arm.
    if matches!(
        rule.kind,
        PatchPresetKind::Empty | PatchPresetKind::Symmetry | PatchPresetKind::Wedge
    ) {
        return Ok(spec(patch_class(rule.kind)));
    }
    if rule.kind != PatchPresetKind::Wall {
        return Err(Error::Config(format!(
            "patches: rule \"{}\" has no \"{field_name}\" condition, \
             and this case solves {field_name} (initial.{field_name} is given)",
            rule.pattern
        )));
    }

    let treatment = rule.wall_treatment.unwrap_or(case_default).to_case();
    let setting = format!("patches: rule \"{}\"", rule.pattern);
    let treatment = if turbulence_kind == Some(TurbulenceKind::Ras) {
        crate::io::case::validate_low_re_wall_treatment(
            &format!("{setting} wallTreatment (\"lowRe\" together with turbulence.model)"),
            model_name.unwrap_or(""),
            treatment,
        )?
    } else {
        treatment
    };
    // SPEC-LIT §30.1, §162.7 (T20-TRB-04c, D1/D3): under LES `nut`'s wall row
    // is §30.1's, ahead of `Roughness::resolve`, so `rough` is R-L1 before any
    // `Ks` question. A hybrid (§57) runs the RAS wall route and keeps §29.1's.
    if turbulence_kind == Some(TurbulenceKind::Les) && field_name == "nut" && !is_hybrid(model_name) {
        let t = treatment.les_nut_type_at(&format!("{setting} wallTreatment (turbulence.kind LES)"))?;
        return Ok(spec(t));
    }
    let roughness = crate::io::case::Roughness::resolve(
        treatment,
        rule.ks.map(|v| v as Scalar),
        rule.cs.map(|v| v as Scalar),
        &setting,
    )?;
    // SPEC-LIT §162.5 (T20-TRB-04b, D10): under LES the only `k` is kEqn's
    // subgrid energy, which no RAS wall function sets - `fixedValue 0` on a
    // resolved (lowRe) wall, `zeroGradient` beside a wall-modelled `nut`.
    if turbulence_kind == Some(TurbulenceKind::Les) && field_name == "k" {
        return Ok(if treatment == crate::io::case::WallTreatment::LowRe {
            let mut s = spec("fixedValue");
            s.value = vec![0.0];
            s
        } else {
            spec("zeroGradient")
        });
    }
    Ok(wall_preset_bc_spec(treatment, roughness, field_name))
}

/// True when `model_name` is a hybrid RANS-LES model (§57) - stated under
/// `"kind": "LES"`, but its walls run the RAS route (`WallFaces::from_case`).
fn is_hybrid(model_name: Option<&str>) -> bool {
    model_name.is_some_and(|m| crate::models::registry::available_hybrid_models().contains(&m))
}

/// SPEC-LIT §165.4: `turbulence.coeffs`, checked against the model's row of
/// [`crate::models::registry::JSON_COEFF_KEYS`] and kept in the case's
/// (`BTreeMap`) order. Refused by name: a model with no row (RC1), a key
/// outside the row (RC2), a constant the wall functions share (RC3, §15.6), a
/// value that is not a number (RC4), and one coefficient under two names (RC5).
fn lower_turbulence_coeffs(t: &JsonTurbulence) -> Result<Vec<(String, f64)>> {
    use crate::models::registry::{json_coeff_keys, JsonModelKind, WALL_SHARED_KEYS};
    if t.coeffs.is_empty() {
        return Ok(Vec::new());
    }
    let model = &t.model;
    let (kind, word) = match t.kind {
        TurbulenceKind::Ras => (JsonModelKind::Ras, "RAS"),
        TurbulenceKind::Les => (JsonModelKind::Les, "LES"),
    };
    let refuse = |what: String| Err(Error::Config(format!("turbulence.coeffs: {what} (SPEC-LIT §165.4)")));
    let Some((canonical, keys)) = json_coeff_keys(kind, model) else {
        return refuse(format!(
            "coefficients are stated for the {word} model \"{model}\", which has none this format \
             carries - laminar, a hybrid (whose DES block is the dictionary format's) or a name \
             outside the registries"
        ));
    };
    for (key, value) in &t.coeffs {
        let k = key.as_str();
        if !keys.contains(&k) {
            if WALL_SHARED_KEYS.contains(&k) {
                let instead = if matches!(k, "kappa" | "E") {
                    "set it in turbulence.wallFunctions"
                } else {
                    "state it in a dictionary-format case, or leave the default"
                };
                return refuse(format!(
                    "\"{key}\" under \"{model}\" is shared with the wall functions (SPEC-LIT 15.6), \
                     and this format does not carry it to them - {instead}"
                ));
            }
            return refuse(format!(
                "\"{key}\" is not one of the {canonical} coefficients this format carries ({})",
                keys.join(", ")
            ));
        }
        if !value.is_finite() {
            return refuse(format!("{key} = {value} is not a finite coefficient"));
        }
    }
    // The dictionary reader takes `Ck` over `Cd` and says nothing.
    if canonical == "Deardorff" && t.coeffs.contains_key("Ck") && t.coeffs.contains_key("Cd") {
        return refuse(format!("\"Ck\" and \"Cd\" name the same {canonical} coefficient; state one"));
    }
    Ok(t.coeffs.iter().map(|(k, v)| (k.clone(), *v)).collect())
}

/// Every patch NAME actually present in the mesh: the six boundary slots plus
/// any window - the keys [`LoweredScalarField::boundary`] /
/// [`LoweredVectorField::boundary`] must cover.
fn mesh_patch_names(block: &BlockSpec) -> Vec<String> {
    let mut names: Vec<String> = block.patch_name.to_vec();
    for w in &block.windows {
        names.push(w.name.clone());
    }
    names
}

// --------------------------------------------------------- numerics/controls

fn build_algorithm(a: &JsonAlgorithm, non_orth: usize) -> AlgorithmControls {
    AlgorithmControls {
        dict: match a.kind {
            AlgorithmKind::Simple => "SIMPLE",
            AlgorithmKind::Piso => "PISO",
            AlgorithmKind::Pimple => "PIMPLE",
        },
        consistent: false,
        n_correctors: a.correctors.unwrap_or(1),
        n_outer_correctors: a.outer_correctors.unwrap_or(1),
        momentum_predictor: true,
        n_non_orth_correctors: non_orth,
    }
}

/// One equation's solver settings out of the ORDERED `numerics.solvers`
/// array - first match wins, same mechanism as [`resolve_patch_rule`]. A
/// `var` no rule matches keeps [`SolverControls::default`], exactly as an
/// OpenFOAM case with no `solvers/<var>` entry at all does in
/// `crate::io::case::read_solver_controls`.
fn solver_for(solvers: &[JsonSolverRule], var: &str) -> Result<SolverControls> {
    for rule in solvers {
        let re = Regex::new(&rule.pattern).map_err(Error::Config)?;
        if !re.is_match(var) {
            continue;
        }
        let mut sc = SolverControls::default();
        sc.solver = LinearSolverKind::from_name(&rule.solver)?;
        sc.precon = Preconditioner::from_name_for(&rule.preconditioner, var)?;
        sc.tolerance = rule.tolerance as Scalar;
        sc.rel_tol = rule.rel_tol as Scalar;
        sc.max_iter = rule.max_iter;
        // SPEC-LIT 141.7: a `gamg` block belongs to a GAMG the rule names;
        // on any other rule it would be read by nobody (SPEC-LIT 13.4.1).
        if let Some(g) = &rule.gamg {
            let p = format!("numerics.solvers[\"{}\"].gamg.", rule.pattern);
            if sc.solver != LinearSolverKind::Gamg && sc.precon != Preconditioner::Gamg {
                return Err(Error::Config(format!(
                    "{}: the rule's solver is {} and its preconditioner {}, so no GAMG \
                     would read this block; name GAMG as the solver or the \
                     preconditioner, or remove the block (SPEC-LIT 141.7)",
                    p.trim_end_matches('.'),
                    sc.solver.name(),
                    sc.precon.name()
                )));
            }
            sc.gamg = g.lower(&p)?;
        }
        return Ok(sc);
    }
    Ok(SolverControls::default())
}

// ============================================================== JsonCase

impl JsonCase {
    /// Map the parsed tree onto the solver's own control types.
    pub fn lower(&self) -> Result<LoweredCase> {
        // SPEC-LIT 157.3: `mesh.sector` lowers onto the gatemesh
        // `SectorSpec` and owns the mesh when it is present. Its refusal
        // list runs BEFORE any mesh is built, so a sector case answers for
        // itself and not as a box (or a wedge) first.
        //
        // SPEC-LIT §158.10: the mesh KIND is answered before either: a
        // cartesian case must state its bounds, cells and boundaries, and a
        // polymesh case reads the polyMesh it names, once, here.
        let poly_mesh = polymesh_of(self)?;
        let sector = sector_spec_of(&self.mesh, &self.patches)?;
        if sector.is_some() && self.motion.is_some() {
            return Err(Error::Config(
                "motion: a moving mesh beside mesh.sector is refused - a sector \
                 case has no motion path (SPEC-LIT 157.3)"
                    .to_string(),
            ));
        }
        // SPEC-LIT §158.10: a polymesh case has no block - its patches are
        // the file's, and `build_block` is the cartesian route's.
        let (block, windows) = if poly_mesh.is_some() {
            (BlockSpec::default(), Vec::new())
        } else {
            build_block(&self.mesh, &self.patches)?
        };

        // SPEC-LIT 119.3: `mesh.wedge` lowers onto the 119.0 `WedgeSpec`
        // (`None` for every case without it), and a moving mesh on a wedge
        // is refused - the refusal list ran in `build_block`, before any
        // mesh; this is its last bullet.
        let wedge = wedge_spec_of(&self.mesh, &block, &self.patches)?;
        if wedge.is_some() && self.motion.is_some() {
            return Err(Error::Config(
                "motion: a moving mesh on a wedge is refused - a wedge case has no \
                 motion path (SPEC-LIT 119.3)"
                    .to_string(),
            ));
        }

        // ---- physics --------------------------------------------------
        let nu = self.physics.fluid.nu as Scalar;
        let fluid = ScalarTransportCoeffs {
            pr: self.physics.fluid.pr as Scalar,
            prt: self.physics.fluid.prt as Scalar,
        };
        // SPEC-LIT S37.4. Absent is `constant`, which is what every case
        // written before S37 existed means; an unrecognised spelling is a
        // S13.4 error naming both, resolved HERE rather than at the point of
        // use so a case that names it is refused before any GPU work starts.
        let prt_model = match &self.physics.fluid.prt_model {
            Some(w) => PrtModel::parse("physics.fluid.PrtModel", w)?,
            None => PrtModel::Constant,
        };
        // SPEC-LIT S38.7. Absent is `Newtonian`, which is what every case
        // written before S38 existed means, and resolving it HERE means an
        // unrecognised model, or a coefficient no model reads, is refused
        // before any GPU work starts.
        let rheology = match &self.physics.fluid.rheology {
            Some(r) => r.lower()?,
            None => crate::rheology::RheologyCoeffs::default(),
        };
        // SPEC-LIT 121.7: both forms lower through the ONE table in
        // `BuoyancyForm::lower`, which owns every refusal (a beta under the
        // density ratio, a boussinesq without one, a beta it cannot run) so
        // this format and the dictionary route cannot drift apart.
        let buoyancy = BuoyancyCoeffs {
            g: to_vec3(self.physics.gravity),
            t_ref: self.physics.fluid.t_ref as Scalar,
            t_min: BuoyancyCoeffs::default().t_min,
            form: BuoyancyForm::lower(
                "physics.buoyancy",
                self.physics.buoyancy.name(),
                "physics.fluid.beta",
                self.physics.fluid.beta,
            )?,
        };

        // ---- turbulence -------------------------------------------------
        let mut wall = WallFunctionCoeffs::default();
        let (turbulence_model, turbulence_kind) = if let Some(t) = &self.turbulence {
            wall.kappa = t.wall_functions.kappa as Scalar;
            wall.e = t.wall_functions.e as Scalar;
            (Some(t.model.clone()), Some(t.kind))
        } else {
            (None, None)
        };
        wall.y_plus_lam = compute_y_plus_lam(wall.kappa, wall.e);
        // SPEC-LIT §29.1 route (b): the case-level default every wall
        // patch's per-field types (and, per §29.3, `T`'s) expand to unless a
        // patch or a field overrides it. `standard` when the case solves no
        // turbulence at all - a laminar case with walls still needs a `T`
        // completion if it carries a temperature equation.
        let wall_treatment_default = self
            .turbulence
            .as_ref()
            .map(|t| t.wall_treatment)
            .unwrap_or_default();
        let turbulence_coeffs = match &self.turbulence {
            Some(t) => lower_turbulence_coeffs(t)?,
            None => Vec::new(),
        };

        // Which dissipation variable this case's MODEL transports fills the
        // one dissipation slot of `TurbulenceControls` - the same rule, and
        // the same reason, as `crate::io::case::dissipation_key`. This used
        // to be `"epsilon"` unconditionally for the solver and
        // epsilon-then-omega for the relaxation, so a `kOmega` JSONC case
        // took `solvers[match=epsilon]` for its omega equation.
        let model_name = self
            .turbulence
            .as_ref()
            .map(|t| t.model.as_str())
            .unwrap_or("");
        let diss = crate::io::case::dissipation_from_model(model_name).unwrap_or_else(|| {
            if self.numerics.div.contains_key("div(phi,omega)")
                && !self.numerics.div.contains_key("div(phi,epsilon)")
            {
                "omega"
            } else {
                "epsilon"
            }
        });

        let mut turb = TurbulenceControls::default();
        turb.k_solver = solver_for(&self.numerics.solvers, "k")?;
        turb.epsilon_solver = solver_for(&self.numerics.solvers, diss)?;
        if let Some(v) = self.numerics.relaxation.get("k") {
            turb.k_relax = *v as Scalar;
        }
        if let Some(v) = self.numerics.relaxation.get(diss) {
            turb.eps_relax = *v as Scalar;
        }

        // ---- numerics: schemes ------------------------------------------
        let mut div: BTreeMap<String, DivEntry> = BTreeMap::new();
        for (key, raw) in &self.numerics.div {
            div.insert(key.clone(), parse_div(&format!("numerics.div.{key}"), raw)?);
        }
        if !div.contains_key("default") {
            return Err(Error::Config(
                "numerics.div: missing the required \"default\" entry".to_string(),
            ));
        }
        let default_div = div["default"];

        // `TurbulenceControls::div_scheme`/`bounded_convection` are the `k`
        // EQUATION's own convection scheme, not the momentum equation's -
        // `crate::io::case::read_fv_schemes`'s own comment says so
        // explicitly ("every equation reads ITS OWN entry"), and its code
        // reads `div(phi,k)` here, never `div(phi,U)`. An earlier version of
        // this function read `div(phi,U)` instead, which the B3 phase-1 gate
        // (`docs/05-io-redesign.md`) caught: `cases/plume.jsonc` and
        // `cases/plumeB` converged to visibly different `k`/`epsilon` because
        // the k equation was being assembled with U's scheme
        // (`linearUpwind`, unbounded) instead of its own
        // (`bounded upwind`) - a different number of matrix coefficients
        // from the very first outer iteration. `div(phi,U)` itself is still
        // available to a driver that solves momentum, through
        // `LoweredCase::div_for("div(phi,U)")`; it was never right for this
        // field.
        let kk = div.get("div(phi,k)").copied().unwrap_or(default_div);
        turb.div_scheme = kk.scheme;
        turb.bounded_convection = kk.bounded;

        // The MODEL decides which entry fills the one dissipation slot -
        // `crate::io::case::dissipation_key` records what asking the
        // dictionary instead used to cost. `cases/plume.jsonc` names BOTH
        // `div(phi,epsilon)` and `div(phi,omega)`, exactly as the OpenFOAM
        // case it mirrors does.
        let eps_key = format!("div(phi,{diss})");
        let ee = div.get(&eps_key).copied().unwrap_or(default_div);
        turb.eps_div_scheme = ee.scheme;
        turb.eps_bounded_convection = ee.bounded;

        let grad = parse_grad("numerics.grad", &self.numerics.grad)?;
        turb.grad_scheme = grad;

        let laplacian_sn_grad =
            parse_sn_grad("numerics.laplacian.snGrad", &self.numerics.laplacian.sn_grad)?;
        turb.sn_grad = laplacian_sn_grad;
        turb.n_non_orth_correctors = self.numerics.laplacian.non_orthogonal_correctors;

        let ddt = DdtScheme::parse(&self.numerics.ddt)?;
        turb.ddt = ddt;
        turb.steady = ddt.is_steady();

        let mut algorithm = build_algorithm(&self.numerics.algorithm, turb.n_non_orth_correctors);

        // SPEC-LIT §31.3: `run.endTime`, `numerics.ddt` and `numerics.algorithm`
        // are three settings a case can get individually right and jointly
        // nonsensical - a shipped transient case named `SIMPLE` while being
        // run transiently, and diverged to Inf around step 20.
        crate::io::case::check_transient_algorithm_contract(
            self.run.end_time as Scalar,
            ddt,
            &mut algorithm,
        )?;

        let p_solver = solver_for(&self.numerics.solvers, "p")?;
        let u_solver = solver_for(&self.numerics.solvers, "U")?;

        // ---- run ----------------------------------------------------------
        turb.delta_t = self.run.delta_t as Scalar;
        if self.run.end_time > 0.0 {
            turb.n_outer_iterations = if turb.steady {
                self.run.end_time as Label
            } else {
                (self.run.end_time / self.run.delta_t + 0.5) as Label
            };
        }
        let run = RunControl {
            end_time: self.run.end_time as Scalar,
            delta_t: self.run.delta_t as Scalar,
            written: [self.run.end_time, self.run.delta_t],
            adjust_time_step: self.run.adjust_time_step,
            max_co: self.run.max_co.map(|v| v as Scalar),
            max_delta_t: self.run.max_delta_t.map(|v| v as Scalar),
        };

        // ---- fields ---------------------------------------------------
        // SPEC-LIT §122.6: the gas, then the compressible presets' refusals,
        // before any field is lowered.
        let compressible = self.physics.compressible.as_ref().map(|c| c.gas()).transpose()?;
        validate_freestream_rules(&self.patches, compressible.as_ref(), self.initial.t)?;
        validate_fixed_profile_rules(&self.patches)?;

        // SPEC-LIT §20.12: the two-phase block and the fraction's keys.
        let vof = self.vof.as_ref().map(|v| v.lower(&self.physics, self.initial.t)).transpose()?;
        validate_alpha_keys(self)?;

        // ---- SPEC-LIT 125.8.1: initial.regions --------------------------
        // Lowered here, BEFORE any field, so a case that names a region it
        // cannot state is refused before any GPU work - the same place the
        // compressible presets' refusals run. Each region's own statement is
        // checked first, and only then the driver gate - the one order in
        // which every refusal below is reachable, since a compressible case
        // without `initial.T` has already been refused above.
        let mut initial_regions: Vec<LoweredInitialRegion> = Vec::with_capacity(self.initial.regions.len());
        for (i, r) in self.initial.regions.iter().enumerate() {
            if r.u.is_none() && r.p.is_none() && r.t.is_none() && r.alpha.is_none() {
                return Err(Error::Config(format!(
                    "initial.regions[{i}]: the box states none of U, p, T or alpha - a region that \
                     overrides nothing is not a setting (SPEC-LIT 125.8.1)"
                )));
            }
            for k in 0..3 {
                let (lo, hi) = (r.bounds.min[k], r.bounds.max[k]);
                if !lo.is_finite() || !hi.is_finite() || lo > hi {
                    return Err(Error::Config(format!(
                        "initial.regions[{i}].box: min[{k}] {lo} > max[{k}] {hi} or a bound is \
                         not finite - a region's box is a finite, ordered pair per axis \
                         (SPEC-LIT 125.8.1)"
                    )));
                }
            }
            if let Some(t) = r.t {
                if self.initial.t.is_none() {
                    return Err(Error::Config(format!(
                        "initial.regions[{i}].T: the case states no initial.T - there is no \
                         temperature to override (SPEC-LIT 125.8.1)"
                    )));
                }
                if t <= 0.0 {
                    return Err(Error::Config(format!(
                        "initial.regions[{i}].T {t} is not positive - the gas law has no state \
                         at or below zero temperature (SPEC-LIT 125.8.1)"
                    )));
                }
            }
            initial_regions.push(LoweredInitialRegion {
                min: r.bounds.min,
                max: r.bounds.max,
                u: r.u,
                p: r.p,
                t: r.t,
                alpha: r.alpha,
            });
        }
        // The driver gate, after each stated region has been checked to
        // state something a gas law could carry: ONLY `ofgpu-compressible`
        // applies regions, so any other driver must not lower a case that
        // names one - a run would silently ignore it. SPEC-LIT 159.12: the
        // exception is a case that states a dust.cloud - `ofgpu-lowmach`
        // applies its regions as the hot kernel that lights the cloud. SPEC-LIT
        // 20.12: and a case with a `vof` block, whose regions `ofgpu-vof`
        // applies.
        let cloud_stated = self.dust.as_ref().and_then(|d| d.cloud.as_ref()).is_some();
        if !initial_regions.is_empty() && compressible.is_none() && !cloud_stated && vof.is_none() {
            return Err(Error::Config(
                "initial.regions: only ofgpu-compressible applies regions - the case must \
                 state physics.compressible for its gas law to carry them (SPEC-LIT 125.8.1); \
                 ofgpu-lowmach applies them to a case that states a dust.cloud (SPEC-LIT 159.12), \
                 and ofgpu-vof to a case that states a vof block (SPEC-LIT 20.12)."
                    .to_string(),
            ));
        }

        // SPEC-LIT §158.10: a polymesh case's patch names are the file's, in
        // file order; every other case's are the block's.
        let mut names = match &poly_mesh {
            Some(raw) => raw.patches.iter().map(|p| p.name.clone()).collect(),
            None => mesh_patch_names(&block),
        };
        // SPEC-LIT 119.3: on a wedge PIPE (`bounds.min[0] == 0`) the 119.0
        // mesh writes no patch on the axis - the `xmin` name stands for no
        // patch, so no lowered field may carry a boundary entry under it.
        // `mesh.regions` is refused on a wedge, so `names` is exactly the
        // six slot names in order here and `remove(0)` is the `xmin` one.
        if wedge.is_some() && self.mesh.bounds.min[0] == 0.0 {
            names.remove(0);
        }
        // SPEC-LIT 157.3: on a sector mesh the `xmin` name stands for the
        // APEX, which has no faces - exactly the wedge pipe's axis - so no
        // lowered field may carry a boundary entry under it.
        if sector.is_some() {
            names.remove(0);
        }
        let ambient_t = self.initial.t.map(|v| v as Scalar).unwrap_or(0.0);

        let mut u_boundary = BTreeMap::new();
        let mut p_boundary = BTreeMap::new();
        let mut t_boundary: BTreeMap<String, PatchFieldSpec> = BTreeMap::new();
        for name in &names {
            let rule = resolve_patch_rule(&self.patches, name)?;
            u_boundary.insert(name.clone(), u_spec_for(rule)?);
            p_boundary.insert(name.clone(), p_spec_for(rule));
            if self.initial.t.is_some() {
                let treatment = rule.wall_treatment.unwrap_or(wall_treatment_default).to_case();
                // SPEC-LIT §32's second finding, same check as
                // `turb_field_spec`'s own: `T`'s own `lowRe` row (§29.3,
                // "pins the molecular resistance") is only meaningful when
                // `lowRe` itself is - an LES case (`turbulence_kind ==
                // Les`) skips it, same reasoning as there.
                let treatment = if turbulence_kind == Some(TurbulenceKind::Ras) {
                    crate::io::case::validate_low_re_wall_treatment(
                        &format!(
                            "patches: rule \"{}\" T wallTreatment (\"lowRe\" together with \
                             turbulence.model)",
                            rule.pattern
                        ),
                        turbulence_model.as_deref().unwrap_or(""),
                        treatment,
                    )?
                } else {
                    treatment
                };
                t_boundary.insert(name.clone(), t_spec_for(rule, ambient_t, treatment)?);
            }
        }

        let u_field = LoweredVectorField {
            name: "U".to_string(),
            dimensions: "[0 1 -1 0 0 0 0]".to_string(),
            internal_uniform: to_vec3(self.initial.u),
            boundary: u_boundary,
        };
        let p_field = LoweredScalarField {
            name: "p".to_string(),
            dimensions: "[0 2 -2 0 0 0 0]".to_string(),
            internal_uniform: self.initial.p as Scalar,
            boundary: p_boundary,
        };
        let t_field = self.initial.t.map(|t| LoweredScalarField {
            name: "T".to_string(),
            dimensions: "[0 0 0 1 0 0 0]".to_string(),
            internal_uniform: t as Scalar,
            boundary: t_boundary,
        });

        // SPEC-LIT §20.12: phase 1's fraction, on the same patches.
        let alpha_field = match (&vof, self.initial.alpha) {
            (Some(v), Some(a)) => {
                let mut boundary = BTreeMap::new();
                for name in &names {
                    let rule = resolve_patch_rule(&self.patches, name)?;
                    boundary.insert(name.clone(), alpha_spec_for(rule)?);
                }
                Some(LoweredScalarField {
                    name: format!("alpha.{}", v.names[0]),
                    dimensions: "[0 0 0 0 0 0 0]".to_string(),
                    internal_uniform: a as Scalar,
                    boundary,
                })
            }
            _ => None,
        };

        // ---- turbulence closure fields ---------------------------------
        // Dimensions match what `crate::field_setup`'s own drivers write
        // back out - see e.g. `src/bin/k_epsilon.rs`'s `out_k.dimensions`.
        let turb_field = |value: Option<f64>, name: &str, dims: &str| -> Result<Option<LoweredScalarField>> {
            let Some(v0) = value else { return Ok(None) };
            let mut boundary = BTreeMap::new();
            for pname in &names {
                let rule = resolve_patch_rule(&self.patches, pname)?;
                boundary.insert(
                    pname.clone(),
                    turb_field_spec(
                        wall_treatment_default,
                        rule,
                        name,
                        turbulence_kind,
                        turbulence_model.as_deref(),
                    )?,
                );
            }
            Ok(Some(LoweredScalarField {
                name: name.to_string(),
                dimensions: dims.to_string(),
                internal_uniform: v0 as Scalar,
                boundary,
            }))
        };

        // SPEC-LIT §162.7 (T20-TRB-04c, D4, R-L3): an LES wall model lives on
        // `nut`'s wall faces, so a wall rule asking for one needs a `nut` field.
        if turbulence_kind == Some(TurbulenceKind::Les)
            && self.initial.nut.is_none()
            && !is_hybrid(turbulence_model.as_deref())
        {
            for pname in &names {
                let rule = resolve_patch_rule(&self.patches, pname)?;
                let t = rule.wall_treatment.unwrap_or(wall_treatment_default).to_case();
                if rule.kind != PatchPresetKind::Wall
                    || rule.nut.is_some()
                    || t == crate::io::case::WallTreatment::LowRe
                {
                    continue;
                }
                return Err(Error::Config(format!(
                    "patches: rule \"{}\" gives its walls wallTreatment \"{}\" (turbulence.kind LES), \
                     a wall model that lives on nut's wall faces (SPEC-LIT 30.1), but the case states \
                     no initial.nut, so no nut field is lowered and those walls would run with no wall \
                     model; state initial.nut (0 is the usual start), or give the walls wallTreatment \
                     \"lowRe\" for a resolved wall",
                    rule.pattern,
                    t.name()
                )));
            }
        }
        let mut k_field = turb_field(self.initial.k, "k", "[0 2 -2 0 0 0 0]")?;
        let mut epsilon_field = turb_field(self.initial.epsilon, "epsilon", "[0 2 -3 0 0 0 0]")?;
        let mut omega_field = turb_field(self.initial.omega, "omega", "[0 0 -1 0 0 0 0]")?;
        let mut nut_field = turb_field(self.initial.nut, "nut", "[0 2 -1 0 0 0 0]")?;
        // T20-TRB-02a (SPEC-LIT 58.1, 89.1, 91.1): the three fields beyond
        // the four. They take no part in the §29.1 consistency row below.
        let nu_tilda_field = turb_field(self.initial.nu_tilda, "nuTilda", "[0 2 -1 0 0 0 0]")?;
        let gamma_field = turb_field(self.initial.gamma, "gamma", "[0 0 0 0 0 0 0]")?;
        let re_thetat_field = turb_field(self.initial.re_thetat, "ReThetat", "[0 0 0 0 0 0 0]")?;

        // ---- SPEC-LIT §29.1 point 3: the consistency contract -------------
        //
        // Wired here because this is the one place all four turbulence
        // fields' resolved patch types are available together, after every
        // route above (explicit per-field, per-patch `treatment`, case
        // default) has already had its say on each field independently.
        for pname in &names {
            let rule = resolve_patch_rule(&self.patches, pname)?;
            if rule.kind != PatchPresetKind::Wall {
                continue;
            }

            let kind_of = |f: &Option<LoweredScalarField>, field: &str| -> Result<Option<BcKind>> {
                match f {
                    Some(lf) => {
                        let s = lf
                            .boundary
                            .get(pname)
                            .expect("every patch name was inserted into this field above");
                        Ok(Some(BcKind::from_name(&s.type_name, field, pname)?))
                    }
                    None => Ok(None),
                }
            };

            let nut_kind = kind_of(&nut_field, "nut")?;
            let k_kind = kind_of(&k_field, "k")?;
            let epsilon_kind = kind_of(&epsilon_field, "epsilon")?;
            let omega_kind = kind_of(&omega_field, "omega")?;

            let corrected = crate::field_setup::validate_wall_row(
                pname,
                crate::field_setup::WallRow {
                    nut: nut_kind,
                    k: k_kind,
                    epsilon: epsilon_kind,
                    omega: omega_kind,
                },
            )?;

            let write_back =
                |f: &mut Option<LoweredScalarField>, before: Option<BcKind>, after: Option<BcKind>| {
                    if before == after {
                        return;
                    }
                    if let (Some(lf), Some(k)) = (f.as_mut(), after) {
                        lf.boundary.get_mut(pname).expect("present above").type_name =
                            crate::field_setup::bc_kind_name(k).to_string();
                    }
                };
            write_back(&mut nut_field, nut_kind, corrected.nut);
            write_back(&mut k_field, k_kind, corrected.k);
            write_back(&mut epsilon_field, epsilon_kind, corrected.epsilon);
            write_back(&mut omega_field, omega_kind, corrected.omega);
        }

        // ---- SPEC-LIT §18/§31: sources[] -----------------------------------
        let mut sources: Vec<crate::sources::SourceSpec> = Vec::new();
        for (i, src) in self.sources.iter().enumerate() {
            match src {
                JsonSource::MomentumSource { field, body_force } => {
                    if field != "U" {
                        return Err(Error::Config(format!(
                            "sources[{i}] (momentumSource): field \"{field}\" - a body \
                             force is a vector and only the momentum equation (\"U\") \
                             has a direction for it to point in (SPEC-LIT §18)"
                        )));
                    }
                    let b = to_vec3(*body_force);
                    if !(b.x.is_finite() && b.y.is_finite() && b.z.is_finite()) {
                        return Err(Error::Config(format!(
                            "sources[{i}] (momentumSource): bodyForce ({} {} {}) is not \
                             finite",
                            b.x, b.y, b.z
                        )));
                    }
                    sources.push(crate::sources::SourceSpec {
                        name: format!("momentumSource{i}"),
                        field: field.clone(),
                        selector: crate::sources::CellSelector::All,
                        term: Some(crate::sources::SourceTerm::BodyForce(b)),
                        heat_release: None,
                    });
                }
                JsonSource::Thermostat {
                    target,
                    tau,
                    weighting,
                    direction,
                } => {
                    if !target.is_finite() {
                        return Err(Error::Config(format!(
                            "sources[{i}] (thermostat): target {target} is not \
                             a finite temperature"
                        )));
                    }
                    if let Some(t) = tau {
                        if !(*t > 0.0) || !t.is_finite() {
                            return Err(Error::Config(format!(
                                "sources[{i}] (thermostat): tau {t} is not a \
                                 usable relaxation time"
                            )));
                        }
                    }
                    // SPEC-LIT §35.3.7. Absent is `uniform`, the default
                    // §35.3.6 keeps deliberately; any other spelling is a
                    // §13.4 error naming the two that exist.
                    let spelled = weighting.as_deref().unwrap_or("uniform");
                    let weighting = match crate::sources::ThermostatWeighting::parse(spelled) {
                        Some(w) => w,
                        None => unsupported(
                            &format!("sources[{i}].weighting"),
                            spelled,
                            &["uniform", "massFlux"],
                            "uniform, SPEC-LIT §35.1's volume-weighted form",
                            crate::sources::ThermostatWeighting::Uniform,
                        )?,
                    };
                    sources.push(crate::sources::SourceSpec {
                        name: format!("thermostat{i}"),
                        field: "T".to_string(),
                        selector: crate::sources::CellSelector::All,
                        term: Some(crate::sources::SourceTerm::Thermostat {
                            target: *target as Scalar,
                            tau: tau.map(|t| t as Scalar),
                            weighting,
                            direction: direction.map(to_vec3),
                        }),
                        heat_release: None,
                    });
                }
            }
        }

        let motion = self.motion.as_ref().map(JsonMotion::lower).transpose()?;
        // SPEC-LIT §157.4: the dust case lowers BEFORE the chemistry blocks
        // and owns the case when it lowers at all - an FSC/TFC model's gas is
        // its own two pseudo-species (§152.4), so a `Some` here means
        // `lower_blocks` is not called: the case states neither species nor
        // chemistry, and its combustion keys are the dust model's.
        let cx = crate::io::case_dust::DustContext {
            species: self.species.is_some(),
            chemistry: self.chemistry.is_some(),
            turbulence_kind,
            turbulence_model: turbulence_model.as_deref(),
            compressible: compressible.is_some(),
            gravity: self.physics.gravity,
            initial_t: self.initial.t,
            patch_names: &names,
            rules: &self.patches,
        };
        let dust = crate::io::case_dust::lower_dust(self.combustion.as_ref(), self.dust.as_ref(), &cx)?;
        // SPEC-LIT §159.9: the `dust.cloud` block, against the same context
        // - `lower_dust` has already refused a cloud beside the FSC/TFC
        // model, so what reaches here lowers to the DST-15 seeding.
        let cloud = crate::io::case_dust::lower_cloud(self.combustion.as_ref(), self.dust.as_ref(), &cx)?;
        // SPEC-LIT §137.2 and §137.7: the three chemistry blocks, one
        // lowering; each solved species' field is built on the same patch
        // names and rules as `T`'s. A dust case skips it entirely. SPEC-LIT
        // §133.13: a species block without chemistry lowers to the
        // non-reacting mixture instead (`lower_species_route`).
        let (chem, mixture) = if dust.is_some() {
            (None, None)
        } else {
            use crate::io::case_chem::SpeciesRoute;
            match crate::io::case_chem::lower_species_route(
                crate::io::case_chem::ChemBlocks {
                    species: self.species.as_ref(),
                    chemistry: self.chemistry.as_ref(),
                    combustion: self.combustion.as_ref(),
                },
                crate::io::case_chem::MixingKind::of_model(turbulence_kind, turbulence_model.as_deref()),
                compressible.is_some(),
                Some((&names, &self.patches)),
            )? {
                SpeciesRoute::None => (None, None),
                SpeciesRoute::Reacting(c) => (Some(c), None),
                SpeciesRoute::Mixture(m) => (None, Some(m)),
            }
        };
        // SPEC-LIT §133.13: parcels run beside a reacting case or none.
        if mixture.is_some() && self.parcels.is_some() {
            return Err(Error::Refused(
                "parcels: stated beside a non-reacting species case; parcels run beside a \
                 reacting case or none (SPEC-LIT §137.10), not yet beside a mixture (SPEC-LIT \
                 §133.13)"
                    .into(),
            ));
        }
        // SPEC-LIT §137.2: a mass coupling's vapour is checked against
        // `species.names` (refused without a species block); the parcels'
        // gravity, when the block states none, is the case's.
        let parcels = self
            .parcels
            .as_ref()
            .map(|p| {
                p.lower(chem.as_ref().map(|c| c.species.names.as_slice()), Some(self.physics.gravity))
            })
            .transpose()?;
        // SPEC-LIT §137.2 and §137.8: the radiation block, the one lowering
        // the JSONC and dictionary routes share.
        let radiation = self.radiation.as_ref().map(|r| r.lower()).transpose()?;
        // SPEC-LIT §158.8: the one-domain vent (DST-09) lowers beside nothing
        // that already owns the mesh - the vent splits a BLOCK mesh, and a
        // wedge or a sector is another mesh builder's.
        let vent = self.vent.as_ref().map(|v| v.lower()).transpose()?;
        if vent.is_some() && (wedge.is_some() || sector.is_some()) {
            return Err(Error::Refused(
                "vent: a vent beside mesh.wedge or mesh.sector is not built - the one-domain \
                 vent splits a block mesh (SPEC-LIT §158.8)"
                    .into(),
            ));
        }
        Ok(LoweredCase {
            name: self.name.clone(),
            block,
            windows,
            nu,
            fluid,
            prt_model,
            rheology,
            buoyancy,
            wall,
            turbulence_model,
            turbulence_kind,
            turb,
            algorithm,
            p_solver,
            u_solver,
            relaxation: self
                .numerics
                .relaxation
                .iter()
                .map(|(k, v)| (k.clone(), *v as Scalar))
                .collect(),
            div,
            solvers: self.numerics.solvers.clone(),
            grad,
            laplacian_sn_grad,
            run,
            patch_rules: self.patches.clone(),
            u_field,
            p_field,
            t_field,
            k_field,
            epsilon_field,
            omega_field,
            nut_field,
            nu_tilda_field,
            gamma_field,
            re_thetat_field,
            output: self.output.clone(),
            sources,
            motion,
            wedge,
            sector,
            compressible,
            parcels,
            chem,
            mixture,
            radiation,
            turbulence_coeffs,
            dust,
            cloud,
            vent,
            vof,
            alpha_field,
            initial_regions,
            poly_mesh,
        })
    }
}

// ==========================================================================
//  4. Schema
// ==========================================================================

/// The JSON Schema for [`JsonCase`], generated from these same types by
/// `schemars` - `docs/05-io-redesign.md` section 4.1's whole reason for using
/// `schemars` rather than hand-writing one, since the two cannot then
/// disagree.
pub fn emit_schema() -> String {
    let schema = schemars::schema_for!(JsonCase);
    serde_json::to_string_pretty(&schema).unwrap_or_default()
}

// ==========================================================================
//  Tests
// ==========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn example_path() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/case-example.json")
    }

    #[test]
    fn case_example_parses_and_lowers() {
        let case = read_case_jsonc(&example_path()).expect("docs/case-example.json should parse");
        assert_eq!(case.name, "plumeB");
        assert_eq!(case.mesh.cells, [98, 42, 20]);

        let lowered = case.lower().expect("docs/case-example.json should lower");
        assert_eq!(lowered.block.x.n, 98);
        assert_eq!(lowered.block.y.n, 42);
        assert_eq!(lowered.block.z.n, 20);
        assert_eq!(lowered.block.patch_name[4], "floor");
        assert_eq!(lowered.block.patch_type[4], "wall");
        assert!(!lowered.block.windows.is_empty(), "the inlet window should be carved");
        let w = lowered.block.windows.first().unwrap();
        assert_eq!(w.name, "inlet");
        assert_eq!(w.type_name, "patch");

        // p solves PCG+DIC by exact match; everything else falls to the
        // catch-all PBiCGStab+DILU - first-match-wins on the ORDERED array.
        assert_eq!(lowered.p_solver.solver, crate::io::case::LinearSolverKind::PCG);
        assert_eq!(lowered.u_solver.solver, crate::io::case::LinearSolverKind::PBiCGStab);

        assert!(lowered.t_field.is_some(), "the plume case solves T");
        assert!((lowered.nu - 1.5e-5).abs() < 1e-12);
    }

    /// The B3 phase-1 gate's mesh precondition: `cases/plume.jsonc`'s
    /// in-memory mesh ([`crate::blockgen::build_mesh`], no disk polyMesh at
    /// all) must be BIT-IDENTICAL to `cases/plumeB`'s on-disk one (written by
    /// `ofgpu-generate-mesh plume ../cases/plumeB 98 42 20`, read back
    /// through the ordinary `read_poly_mesh` + `build_host_mesh` path). This
    /// is what makes the driver-level comparison
    /// (`ofgpu_k_epsilon_produces_bit_identical_fields_from_either_format`,
    /// run by the phase-1 gate script) meaningful rather than coincidental:
    /// if the mesh geometry itself is not identical, no field comparison
    /// downstream of it can be either.
    ///
    /// This test is also what caught the actual bug the gate exists to find:
    /// `TextOut::real`'s original 15-significant-digit points format did not
    /// round-trip an `f64` exactly for most nodes of this mesh's x and y
    /// axes (98 and 42 cells - see `blockgen.rs`'s `real` for the fix, 17
    /// digits).
    #[test]
    // f32 (F32-16): mesh must be bit-identical; f32 paths differ by round-off
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn plume_jsonc_mesh_matches_the_generated_openfoam_case_exactly() {
        let jsonc_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../cases/plume.jsonc");
        let case = read_case_jsonc(&jsonc_path).expect("cases/plume.jsonc should parse");
        let lowered = case.lower().expect("cases/plume.jsonc should lower");
        let direct = crate::blockgen::build_mesh(&lowered.block).expect("build_mesh");

        let plumeb_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../cases/plumeB");
        let raw = crate::io::polymesh::read_poly_mesh(&plumeb_dir)
            .expect("read cases/plumeB - run `ofgpu-generate-mesh plume ../cases/plumeB 98 42 20` first");
        let via_disk = crate::io::polymesh::build_host_mesh(&raw).expect("build_host_mesh");

        assert_eq!(direct.n_cells, via_disk.n_cells);
        assert_eq!(direct.n_internal_faces, via_disk.n_internal_faces);
        assert_eq!(direct.n_boundary_faces, via_disk.n_boundary_faces);
        assert_eq!(direct.owner, via_disk.owner, "face-owner addressing must match exactly");
        assert_eq!(direct.neighbour, via_disk.neighbour, "face-neighbour addressing must match exactly");
        assert_eq!(direct.v, via_disk.v, "cell volumes must be bit-identical");
        assert_eq!(direct.c, via_disk.c, "cell centres must be bit-identical");
        assert_eq!(direct.sf, via_disk.sf, "internal face area vectors must be bit-identical");
        assert_eq!(direct.mag_sf, via_disk.mag_sf, "internal face areas must be bit-identical");
        assert_eq!(direct.cf, via_disk.cf, "internal face centres must be bit-identical");
        assert_eq!(direct.weights, via_disk.weights, "interpolation weights must be bit-identical");
        assert_eq!(direct.delta_coeffs, via_disk.delta_coeffs, "delta coefficients must be bit-identical");
        assert_eq!(direct.b_face_cells, via_disk.b_face_cells);
        assert_eq!(direct.b_sf, via_disk.b_sf, "boundary face area vectors must be bit-identical");
        assert_eq!(direct.b_mag_sf, via_disk.b_mag_sf);
        assert_eq!(direct.b_cf, via_disk.b_cf, "boundary face centres must be bit-identical");
        assert_eq!(direct.b_delta_coeffs, via_disk.b_delta_coeffs);

        // Patch identity, not just geometry: same names, same kind, same
        // face ranges, in the same order.
        assert_eq!(direct.patches.len(), via_disk.patches.len());
        for (a, b) in direct.patches.iter().zip(via_disk.patches.iter()) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.kind, b.kind);
            assert_eq!(a.start, b.start);
            assert_eq!(a.size, b.size);
        }
    }

    // ------------------------------------------------------------------
    //  Task G.1: mesh.grading -> GradedAxis
    // ------------------------------------------------------------------

    /// A minimal, parseable case whose mesh block callers mutate before
    /// lowering - `docs/case-example.json` and `cases/plume.jsonc` both carry
    /// far more machinery (sources, windows, a full patch table) than a grading
    /// test needs to exercise `build_block`.
    fn minimal_case_with_mesh(mesh_extra: &str) -> JsonCase {
        let text = format!(
            r#"{{
                "name": "gradingTest",
                "mesh": {{
                    "kind": "cartesian",
                    "bounds": {{ "min": [0,0,0], "max": [1,1,1] }},
                    "cells": [4, 6, 8],
                    "boundaries": {{
                        "xmin": "xa", "xmax": "xb", "ymin": "ya",
                        "ymax": "yb", "zmin": "za", "zmax": "zb"
                    }}{mesh_extra}
                }},
                "physics": {{
                    "gravity": [0,0,0],
                    "fluid": {{ "nu": 1e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }},
                    "buoyancy": "densityRatio"
                }},
                "patches": [ {{ "match": ".*", "kind": "wall" }} ],
                "initial": {{ "U": [0,0,0], "p": 0.0 }},
                "numerics": {{
                    "algorithm": {{ "kind": "SIMPLE" }},
                    "ddt": "steadyState",
                    "div": {{ "default": "Gauss upwind" }},
                    "grad": "Gauss linear",
                    "laplacian": {{ "snGrad": "corrected", "nonOrthogonalCorrectors": 0 }},
                    "solvers": []
                }},
                "run": {{ "endTime": 1.0, "deltaT": 1.0 }}
            }}"#
        );
        // A per-call counter, not just the process id: cargo's test runner
        // is multi-threaded, and every test in this module calls this helper
        // - a shared file name would let two threads race on the same path.
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "case_json_grading_test_{}_{n}.jsonc",
            std::process::id()
        ));
        std::fs::write(&path, text).unwrap();
        let case = read_case_jsonc(&path).expect("minimal grading test case should parse");
        let _ = std::fs::remove_file(&path);
        case
    }

    /// [`minimal_case_with_mesh`]'s text with the two SPEC-LIT 121.7 buoyancy
    /// settings as parameters - the lowering table's fixture. `g` is earth
    /// gravity, non-zero, so the tests can assert the force coefficients
    /// reach the lowered case; parsed from the string through
    /// [`read_case_jsonc_str`], so no temp file is involved.
    fn minimal_case_with_buoyancy(word: &str, beta: Option<f64>) -> JsonCase {
        let beta_json = beta.map_or(String::new(), |b| format!(r#", "beta": {b}"#));
        let text = format!(
            r#"{{
                "name": "bousTest",
                "mesh": {{
                    "kind": "cartesian",
                    "bounds": {{ "min": [0,0,0], "max": [1,1,1] }},
                    "cells": [4, 4, 4],
                    "boundaries": {{
                        "xmin": "xa", "xmax": "xb", "ymin": "ya",
                        "ymax": "yb", "zmin": "za", "zmax": "zb"
                    }}
                }},
                "physics": {{
                    "gravity": [0, 0, -9.81],
                    "fluid": {{ "nu": 1e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15{beta_json} }},
                    "buoyancy": "{word}"
                }},
                "patches": [ {{ "match": ".*", "kind": "wall" }} ],
                "initial": {{ "U": [0,0,0], "p": 0.0 }},
                "numerics": {{
                    "algorithm": {{ "kind": "SIMPLE" }},
                    "ddt": "steadyState",
                    "div": {{ "default": "Gauss upwind" }},
                    "grad": "Gauss linear",
                    "laplacian": {{ "snGrad": "corrected", "nonOrthogonalCorrectors": 0 }},
                    "solvers": []
                }},
                "run": {{ "endTime": 1.0, "deltaT": 1.0 }}
            }}"#
        );
        read_case_jsonc_str(&text, "fixture").expect("minimal buoyancy case should parse")
    }

    /// SPEC-LIT 121.7, the happy row: `physics.buoyancy "boussinesq"` with
    /// `physics.fluid.beta` lowers to `Boussinesq { beta }`, with `g` and
    /// `TRef` the case's own.
    #[test]
    fn boussinesq_lowers_with_beta() {
        let low = minimal_case_with_buoyancy("boussinesq", Some(3.4e-3))
            .lower()
            .expect("a boussinesq case with a beta lowers");
        assert_eq!(
            low.buoyancy.form,
            BuoyancyForm::Boussinesq { beta: 3.4e-3 as Scalar }
        );
        assert_eq!(low.buoyancy.g, crate::Vec3::new(0.0, 0.0, -9.81));
        assert_eq!(low.buoyancy.t_ref, 293.15);
    }

    /// The `boussinesq` row without a beta: refused, naming the beta key.
    /// There is no default - SPEC-LIT 121.7 says why.
    #[test]
    fn boussinesq_without_beta_is_refused_by_name() {
        let e = minimal_case_with_buoyancy("boussinesq", None)
            .lower()
            .err()
            .expect("boussinesq without beta is refused");
        let m = format!("{e}");
        assert!(m.contains("physics.fluid.beta"), "{m}");
        assert!(m.contains("boussinesq"), "{m}");
    }

    /// The `densityRatio` row with a beta: refused - nothing reads it
    /// (SPEC-LIT 13.4.1), and the error names the form that would.
    #[test]
    fn beta_under_density_ratio_is_refused() {
        let e = minimal_case_with_buoyancy("densityRatio", Some(3.4e-3))
            .lower()
            .err()
            .expect("beta under the density ratio is refused");
        let m = format!("{e}");
        assert!(m.contains("physics.fluid.beta"), "{m}");
        assert!(m.contains("densityRatio"), "{m}");
    }

    /// The bit-identity requirement Task G.1 names explicitly: a case with NO
    /// `grading` key lowers to the exact same `HostMesh` as before this
    /// feature existed - hashed here (via `PartialEq` on the whole array, the
    /// strongest available check) rather than merely "n matches".
    #[test]
    fn a_case_without_grading_lowers_to_the_same_mesh_as_before() {
        let with_no_grading_key = minimal_case_with_mesh("");
        let with_explicit_uniform_defaults = minimal_case_with_mesh(
            r#", "grading": {} "#,
        );

        let a = with_no_grading_key.lower().expect("lower");
        let b = with_explicit_uniform_defaults.lower().expect("lower");
        assert_eq!(a.block, b.block, "an absent grading block and an empty one must lower identically");

        // Every axis is exactly `GradedAxis::default`'s shape but for lo/hi/n.
        for axis in [&a.block.x, &a.block.y, &a.block.z] {
            assert_eq!(axis.expansion, 1.0);
            assert!(!axis.two_sided);
        }

        let mesh_a = crate::blockgen::build_mesh(&a.block).expect("build_mesh");
        let mesh_b = crate::blockgen::build_mesh(&b.block).expect("build_mesh");
        assert_eq!(mesh_a.c, mesh_b.c, "cell centres must be bit-identical");
        assert_eq!(mesh_a.v, mesh_b.v, "cell volumes must be bit-identical");

        // Hash the node coordinates (what `graded_nodes` actually computes)
        // against a hand-built uniform axis, so this is checked against the
        // pre-grading behaviour itself, not just internal self-consistency.
        use std::hash::{Hash, Hasher};
        fn hash_mesh(m: &crate::mesh::HostMesh) -> u64 {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            for x in &m.c {
                x.x.to_bits().hash(&mut h);
                x.y.to_bits().hash(&mut h);
                x.z.to_bits().hash(&mut h);
            }
            for v in &m.v {
                v.to_bits().hash(&mut h);
            }
            h.finish()
        }
        let uniform_block = crate::blockgen::BlockSpec {
            x: GradedAxis { lo: 0.0, hi: 1.0, n: 4, ..GradedAxis::default() },
            y: GradedAxis { lo: 0.0, hi: 1.0, n: 6, ..GradedAxis::default() },
            z: GradedAxis { lo: 0.0, hi: 1.0, n: 8, ..GradedAxis::default() },
            ..a.block.clone()
        };
        let mesh_ref = crate::blockgen::build_mesh(&uniform_block).expect("build_mesh");
        assert_eq!(hash_mesh(&mesh_a), hash_mesh(&mesh_ref), "grading-free lowering must match a hand-built uniform mesh");
    }

    // ---- SPEC-LIT §31.1: mesh.cyclic ---------------------------------------

    /// [`minimal_case_with_mesh`], but with the `patches` array named too -
    /// the cyclic/patches-conflict tests need a `patches[]` entry that names
    /// a cyclic patch specifically, which the hardcoded `".*"` catch-all in
    /// `minimal_case_with_mesh` cannot express.
    fn case_with_mesh_and_patches(mesh_extra: &str, patches_json: &str) -> Result<JsonCase> {
        let text = format!(
            r#"{{
                "name": "cyclicTest",
                "mesh": {{
                    "kind": "cartesian",
                    "bounds": {{ "min": [0,0,0], "max": [1,1,1] }},
                    "cells": [4, 6, 8],
                    "boundaries": {{
                        "xmin": "xa", "xmax": "xb", "ymin": "ya",
                        "ymax": "yb", "zmin": "za", "zmax": "zb"
                    }}{mesh_extra}
                }},
                "physics": {{
                    "gravity": [0,0,0],
                    "fluid": {{ "nu": 1e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }},
                    "buoyancy": "densityRatio"
                }},
                "patches": {patches_json},
                "initial": {{ "U": [0,0,0], "p": 0.0 }},
                "numerics": {{
                    "algorithm": {{ "kind": "SIMPLE" }},
                    "ddt": "steadyState",
                    "div": {{ "default": "Gauss upwind" }},
                    "grad": "Gauss linear",
                    "laplacian": {{ "snGrad": "corrected", "nonOrthogonalCorrectors": 0 }},
                    "solvers": []
                }},
                "run": {{ "endTime": 1.0, "deltaT": 1.0 }}
            }}"#
        );
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "case_json_cyclic_test_{}_{n}.jsonc",
            std::process::id()
        ));
        std::fs::write(&path, text).unwrap();
        let case = read_case_jsonc(&path);
        let _ = std::fs::remove_file(&path);
        case
    }

    const WALL_CATCH_ALL: &str = r#"[ { "match": ".*", "kind": "wall" } ]"#;

    #[test]
    fn a_cyclic_pair_lowers_to_a_paired_block_spec() {
        let case = case_with_mesh_and_patches(
            r#", "cyclic": [ { "a": "xa", "b": "xb", "transform": "translate" } ]"#,
            WALL_CATCH_ALL,
        )
        .expect("parse");

        let lowered = case.lower().expect("lower");
        assert_eq!(lowered.block.cyclic, vec![0]);
        assert_eq!(lowered.block.patch_type[0], "cyclic");
        assert_eq!(lowered.block.patch_type[1], "cyclic");
        assert_eq!(lowered.block.patch_name[0], "xa");
        assert_eq!(lowered.block.patch_name[1], "xb");
        // Untouched by the pairing.
        assert_eq!(lowered.block.patch_type[2], "wall");
        assert_eq!(lowered.block.patch_type[4], "wall");

        // And it actually builds into a real, checkable mesh.
        let hm = crate::blockgen::build_mesh(&lowered.block).expect("build_mesh");
        assert!(hm.patches.iter().any(|p| p.kind == crate::mesh::PatchKind::Cyclic));
    }

    /// `ya`/`za` are not opposite faces of one axis - a §13.4-shaped error,
    /// not a panic or a silently wrong pairing.
    #[test]
    fn a_cyclic_pair_naming_two_non_opposite_faces_is_an_error() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let case = case_with_mesh_and_patches(
            r#", "cyclic": [ { "a": "ya", "b": "za", "transform": "translate" } ]"#,
            WALL_CATCH_ALL,
        )
        .expect("parse");
        let err = match case.lower() {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected lower() to fail"),
        };
        assert!(err.contains("ya"), "{err}");
        assert!(err.contains("za"), "{err}");
    }

    /// SPEC-LIT §31.1: only `translate` exists; `rotate` is a recognised,
    /// unimplemented setting - a §13.4 error naming `translate`, not a parse
    /// failure (the field itself deserialises fine as a plain string).
    #[test]
    fn a_rotate_cyclic_transform_is_a_13_4_error_naming_translate() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let case = case_with_mesh_and_patches(
            r#", "cyclic": [ { "a": "xa", "b": "xb", "transform": "rotate" } ]"#,
            WALL_CATCH_ALL,
        )
        .expect("parse");
        let err = match case.lower() {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected lower() to fail"),
        };
        assert!(err.contains("translate"), "{err}");
        assert!(err.contains("rotate"), "{err}");
    }

    /// Point 2 of SPEC-LIT §31.1: a patch named in a cyclic pair may not ALSO
    /// be named by a `patches[]` rule - here `xa` gets its own explicit wall
    /// rule ahead of the catch-all, directly contradicting the pairing.
    #[test]
    fn a_cyclic_patch_named_by_a_patches_rule_is_an_error_naming_both() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let case = case_with_mesh_and_patches(
            r#", "cyclic": [ { "a": "xa", "b": "xb", "transform": "translate" } ]"#,
            r#"[ { "match": "xa", "kind": "wall" }, { "match": ".*", "kind": "wall" } ]"#,
        )
        .expect("parse");
        let err = match case.lower() {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected lower() to fail"),
        };
        assert!(err.contains("xa"), "{err}");
        assert!(err.contains("xb"), "{err}");
    }

    /// The mandatory catch-all is not itself a contradiction - every case is
    /// expected to end with one, and it says nothing about `xa`/`xb`
    /// specifically.
    #[test]
    fn the_mandatory_catch_all_does_not_conflict_with_a_cyclic_pair() {
        let case = case_with_mesh_and_patches(
            r#", "cyclic": [ { "a": "xa", "b": "xb", "transform": "translate" } ]"#,
            WALL_CATCH_ALL,
        )
        .expect("parse");
        case.lower().expect("the catch-all alone must not conflict with a cyclic pair");
    }

    /// SPEC-LIT §34.2: the single-pair limit is gone - two pairs (a plane
    /// channel periodic in x and y) both close into the block, and the third
    /// axis is untouched.
    #[test]
    fn two_cyclic_pairs_both_lower_onto_the_block_spec() {
        let case = case_with_mesh_and_patches(
            r#", "cyclic": [
                { "a": "xa", "b": "xb", "transform": "translate" },
                { "a": "ya", "b": "yb", "transform": "translate" }
            ]"#,
            WALL_CATCH_ALL,
        )
        .expect("parse");
        let lowered = case.lower().expect("two pairs must both lower");

        assert_eq!(lowered.block.cyclic, vec![0, 1]);
        assert_eq!(lowered.block.patch_type[0], "cyclic");
        assert_eq!(lowered.block.patch_type[1], "cyclic");
        assert_eq!(lowered.block.patch_type[2], "cyclic");
        assert_eq!(lowered.block.patch_type[3], "cyclic");
        assert_eq!(lowered.block.patch_type[4], "wall", "z is untouched by either pair");
        assert_eq!(lowered.block.patch_type[5], "wall");

        let hm = crate::blockgen::build_mesh(&lowered.block).expect("build_mesh");
        assert_eq!(
            hm.patches.iter().filter(|p| p.kind == crate::mesh::PatchKind::Cyclic).count(),
            4,
            "both pairs' four patches must all come back as PatchKind::Cyclic"
        );
    }

    /// SPEC-LIT §34.2: three pairs is a fully periodic box - every one of the
    /// six patches is cyclic and none is left as the mesh's default wall.
    #[test]
    fn three_cyclic_pairs_close_a_fully_periodic_box() {
        let case = case_with_mesh_and_patches(
            r#", "cyclic": [
                { "a": "xa", "b": "xb", "transform": "translate" },
                { "a": "ya", "b": "yb", "transform": "translate" },
                { "a": "za", "b": "zb", "transform": "translate" }
            ]"#,
            WALL_CATCH_ALL,
        )
        .expect("parse");
        let lowered = case.lower().expect("three pairs must all lower");

        assert_eq!(lowered.block.cyclic, vec![0, 1, 2]);
        assert!(lowered.block.patch_type.iter().all(|t| t == "cyclic"));

        let hm = crate::blockgen::build_mesh(&lowered.block).expect("build_mesh");
        assert_eq!(
            hm.patches.iter().filter(|p| p.kind == crate::mesh::PatchKind::Cyclic).count(),
            6
        );
    }

    /// SPEC-LIT §34.2: "an axis may appear in at most one pair" - here `x` is
    /// claimed twice (once via `xa`/`xb` directly, once via a second pair
    /// that also resolves to axis 0), which must be refused naming the axis
    /// rather than silently pairing whichever came first.
    #[test]
    fn an_axis_named_by_two_cyclic_pairs_is_an_error_naming_the_axis() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let case = case_with_mesh_and_patches(
            r#", "cyclic": [
                { "a": "xa", "b": "xb", "transform": "translate" },
                { "a": "xa", "b": "xb", "transform": "translate" }
            ]"#,
            WALL_CATCH_ALL,
        )
        .expect("parse");
        let err = match case.lower() {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected lower() to fail"),
        };
        assert!(err.contains("mesh.cyclic"), "{err}");
        assert!(err.contains('x'), "{err}");
    }

    // ---- SPEC-LIT §34.1: constraint patches (empty/symmetry) --------------

    /// A JSONC case naming the exact shape `blockgen`'s own `Cavity` preset
    /// builds (four walls, `empty` front/back - `case_block_spec`'s
    /// `CaseKind::Cavity` arm) must close to the SAME mesh as an actual
    /// OpenFOAM-format case of that shape, written to disk and read back
    /// through the ordinary `read_poly_mesh` + `build_host_mesh` path - the
    /// same cell-for-cell contract `plume_jsonc_mesh_matches_the_generated_
    /// openfoam_case_exactly` already holds `wall`/`patch` to, extended to
    /// `empty`. This is the 2-D case §34.1's own doc says JSONC could not
    /// write before ("`wall`, `inlet`, `open` and nothing else").
    #[test]
    fn a_2d_jsonc_case_with_empty_patches_matches_its_openfoam_format_twin() {
        let (nx, ny) = (8usize, 6usize);

        let text = format!(
            r#"{{
                "name": "cavity2d",
                "mesh": {{
                    "kind": "cartesian",
                    "bounds": {{ "min": [0,0,0], "max": [0.1,0.1,0.1] }},
                    "cells": [{nx}, {ny}, 1],
                    "boundaries": {{
                        "xmin": "leftWall", "xmax": "rightWall",
                        "ymin": "fixedWall", "ymax": "movingWall",
                        "zmin": "back", "zmax": "front"
                    }}
                }},
                "physics": {{
                    "gravity": [0,0,0],
                    "fluid": {{ "nu": 1e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }},
                    "buoyancy": "densityRatio"
                }},
                "patches": [
                    {{ "match": "(back|front)", "kind": "empty" }},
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
                "run": {{ "endTime": 1.0, "deltaT": 1.0 }}
            }}"#
        );
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = std::env::temp_dir();
        let jsonc_path = tmp.join(format!("case_json_empty_2d_{}_{n}.jsonc", std::process::id()));
        std::fs::write(&jsonc_path, text).unwrap();
        let case = read_case_jsonc(&jsonc_path).expect("cavity2d jsonc should parse");
        let _ = std::fs::remove_file(&jsonc_path);

        let lowered = case.lower().expect("cavity2d jsonc should lower");
        assert_eq!(lowered.block.patch_type[4], "empty");
        assert_eq!(lowered.block.patch_type[5], "empty");
        let direct = crate::blockgen::build_mesh(&lowered.block).expect("build_mesh");

        let case_dir = tmp.join(format!("case_json_empty_2d_case_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&case_dir);
        crate::blockgen::write_case(&case_dir, crate::blockgen::CaseKind::Cavity, nx, ny, 1)
            .expect("write_case(Cavity) should write an OpenFOAM-format twin");
        let raw = crate::io::polymesh::read_poly_mesh(&case_dir).expect("read the twin back");
        let via_disk = crate::io::polymesh::build_host_mesh(&raw).expect("build_host_mesh");
        let _ = std::fs::remove_dir_all(&case_dir);

        assert_eq!(direct.n_cells, via_disk.n_cells);
        assert_eq!(direct.n_internal_faces, via_disk.n_internal_faces);
        assert_eq!(direct.n_boundary_faces, via_disk.n_boundary_faces);
        assert_eq!(direct.owner, via_disk.owner);
        assert_eq!(direct.neighbour, via_disk.neighbour);
        assert_eq!(direct.v, via_disk.v, "cell volumes must be bit-identical");
        assert_eq!(direct.c, via_disk.c, "cell centres must be bit-identical");
        assert_eq!(direct.sf, via_disk.sf);
        assert_eq!(direct.b_sf, via_disk.b_sf, "boundary face area vectors must be bit-identical");
        assert_eq!(direct.b_cf, via_disk.b_cf);

        assert_eq!(direct.patches.len(), via_disk.patches.len());
        for (a, b) in direct.patches.iter().zip(via_disk.patches.iter()) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.kind, b.kind);
            assert_eq!(a.start, b.start);
            assert_eq!(a.size, b.size);
        }
        assert!(
            direct.patches.iter().any(|p| p.kind == crate::mesh::PatchKind::Empty),
            "the back/front patches must have actually come back as PatchKind::Empty"
        );
    }

    /// SPEC-LIT §34.1: `empty` is only legal across a single cell - here `z`
    /// has 3, and the error must name the slot and the offending count
    /// rather than let a meaningless multi-cell "empty" patch through to the
    /// mesh builder.
    #[test]
    fn empty_on_a_multi_cell_slot_is_refused_naming_the_count() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let case = case_with_mesh_and_patches(
            "",
            r#"[ { "match": "(za|zb)", "kind": "empty" }, { "match": ".*", "kind": "wall" } ]"#,
        )
        .expect("parse");
        // `case_with_mesh_and_patches`'s fixture mesh has cells: [4, 6, 8] -
        // z has 8 cells, not 1.
        let err = match case.lower() {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected lower() to fail"),
        };
        assert!(err.contains("empty"), "{err}");
        assert!(err.contains('8'), "{err}");
        assert!(err.contains("za") || err.contains("zmin"), "{err}");
    }

    /// SPEC-LIT §34.1: a per-field BC on a CONSTRAINT rule (`empty` or
    /// `symmetry`) is a §13.4 error naming the field - the constraint
    /// decides every field, so a rule that also sets one has misunderstood
    /// something the reader can catch. Checked for one representative field
    /// of each per-field family (`U`, a plain [`ScalarBc`]; `k`, a
    /// [`TurbBc`]) - `validate_constraint_rules` handles the rest of the
    /// eleven identically.
    #[test]
    fn a_per_field_bc_on_a_constraint_rule_is_refused_naming_the_field() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);

        let u_case = case_with_mesh_and_patches(
            "",
            r#"[
                { "match": "(za|zb)", "kind": "empty", "U": { "type": "zeroGradient" } },
                { "match": ".*", "kind": "wall" }
            ]"#,
        )
        .expect("parse");
        let err = match u_case.lower() {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected lower() to fail on a U entry"),
        };
        assert!(err.contains("empty"), "{err}");
        assert!(err.contains('U'), "{err}");

        let k_case = case_with_mesh_and_patches(
            "",
            r#"[
                { "match": "(ya|yb)", "kind": "symmetry", "k": { "type": "zeroGradient" } },
                { "match": ".*", "kind": "wall" }
            ]"#,
        )
        .expect("parse");
        let err = match k_case.lower() {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected lower() to fail on a k entry"),
        };
        assert!(err.contains("symmetry"), "{err}");
        assert!(err.contains('k'), "{err}");
    }

    /// SPEC-LIT §34.2: "a pair and a constraint patch on the same slot is a
    /// §13.4 error naming both" - here `xa`/`xb` are both a cyclic pair AND
    /// (via the mandatory-catch-all-preceding rule) named `empty`, which is
    /// a direct contradiction about the same faces.
    #[test]
    fn a_cyclic_pair_naming_an_empty_patch_is_an_error_naming_both() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let case = case_with_mesh_and_patches(
            r#", "cyclic": [ { "a": "xa", "b": "xb", "transform": "translate" } ]"#,
            r#"[ { "match": "xa", "kind": "empty" }, { "match": ".*", "kind": "wall" } ]"#,
        )
        .expect("parse");
        let err = match case.lower() {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected lower() to fail"),
        };
        assert!(err.contains("xa"), "{err}");
        assert!(err.contains("xb"), "{err}");
    }

    /// `blockgen`'s own cases spell this exact shape
    /// (`b.y.expansion = 20.0; b.y.two_sided = true;`, `src/blockgen.rs`'s
    /// `case_block_spec`); the JSONC reader must lower the mirrored JSON key
    /// onto exactly the same two `GradedAxis` fields, on whichever axis names
    /// it.
    #[test]
    fn grading_lowers_onto_graded_axis_exactly_as_blockgen_cases_use_it() {
        let case = minimal_case_with_mesh(
            r#", "grading": { "y": { "expansion": 20.0, "twoSided": true } } "#,
        );
        let lowered = case.lower().expect("case with grading should lower");

        assert_eq!(lowered.block.y.expansion, 20.0);
        assert!(lowered.block.y.two_sided);
        // x and z are untouched.
        assert_eq!(lowered.block.x.expansion, 1.0);
        assert!(!lowered.block.x.two_sided);
        assert_eq!(lowered.block.z.expansion, 1.0);
        assert!(!lowered.block.z.two_sided);

        // And it actually reaches `graded_nodes`: the y-axis is no longer
        // uniformly spaced.
        let nodes = crate::blockgen::graded_nodes(&lowered.block.y);
        let first_cell = nodes[1] - nodes[0];
        let mid_cell = nodes[nodes.len() / 2] - nodes[nodes.len() / 2 - 1];
        assert!(mid_cell > first_cell * 5.0, "two-sided grading should make the centre cell much larger than the wall cell");
    }

    /// One-sided grading (`twoSided` defaulted to `false`) reaches
    /// `GradedAxis` too - the default is one end plain, not "no grading at
    /// all".
    #[test]
    fn one_sided_grading_defaults_two_sided_to_false() {
        let case = minimal_case_with_mesh(r#", "grading": { "x": { "expansion": 4.0 } } "#);
        let lowered = case.lower().expect("lower");
        assert_eq!(lowered.block.x.expansion, 4.0);
        assert!(!lowered.block.x.two_sided);
    }

    #[test]
    fn zero_or_negative_expansion_is_a_strict_error_naming_the_axis() {
        // Strict-mode behaviour depends on the process-wide permissive flag
        // staying `false` - take the same guard the permissive-toggling
        // tests do so this cannot observe another test's `set_permissive(true)`
        // mid-run.
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);

        let case = minimal_case_with_mesh(r#", "grading": { "z": { "expansion": 0.0 } } "#);
        let err = case.lower().err().expect("expected an error").to_string();
        assert!(err.contains("mesh.grading.z.expansion"), "{err}");
        assert!(err.contains("-permissive"), "{err}");

        let case = minimal_case_with_mesh(r#", "grading": { "y": { "expansion": -3.0 } } "#);
        let err = case.lower().err().expect("expected an error").to_string();
        assert!(err.contains("mesh.grading.y.expansion"), "{err}");
        assert!(err.contains("-3"), "{err}");
    }

    #[test]
    fn permissive_substitutes_uniform_for_a_non_physical_expansion() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::reset_warnings();
        crate::io::contract::set_permissive(true);

        let case = minimal_case_with_mesh(r#", "grading": { "y": { "expansion": -1.0 } } "#);
        let lowered = case.lower().expect("permissive should substitute, not fail");
        assert_eq!(lowered.block.y.expansion, 1.0);
        assert!(!lowered.block.y.two_sided);

        crate::io::contract::set_permissive(false);
    }

    #[test]
    fn unknown_grading_key_names_the_json_path() {
        let text = r#"{
            "name": "bad",
            "mesh": {
                "kind": "cartesian",
                "bounds": { "min": [0,0,0], "max": [1,1,1] },
                "cells": [4,4,4],
                "boundaries": {
                    "xmin": "a", "xmax": "a", "ymin": "a",
                    "ymax": "a", "zmin": "a", "zmax": "a"
                },
                "grading": { "y": { "expansion": 2.0, "bogus": true } }
            },
            "physics": {
                "gravity": [0,0,0],
                "fluid": { "nu": 1e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 },
                "buoyancy": "densityRatio"
            },
            "patches": [ { "match": ".*", "kind": "wall" } ],
            "initial": { "U": [0,0,0], "p": 0.0 },
            "numerics": {
                "algorithm": { "kind": "SIMPLE" },
                "ddt": "steadyState",
                "div": { "default": "Gauss upwind" },
                "grad": "Gauss linear",
                "laplacian": { "snGrad": "corrected", "nonOrthogonalCorrectors": 0 },
                "solvers": []
            },
            "run": { "endTime": 1.0, "deltaT": 1.0 }
        }"#;

        let path = std::env::temp_dir().join("case_json_unknown_grading_key_test.jsonc");
        std::fs::write(&path, text).unwrap();
        let err = read_case_jsonc(&path).unwrap_err().to_string();
        let _ = std::fs::remove_file(&path);

        assert!(err.contains("mesh.grading.y"), "{err}");
        assert!(err.contains("bogus"), "{err}");
    }

    /// **The shipped schema has to BE the generated one.**
    ///
    /// `docs/schema/case-1.json` is what a case file's `$schema` points a
    /// human's editor at, and it is a copy of [`emit_schema`]'s output. A
    /// copy drifts: when SPEC-LIT S44 regenerated it, the shipped file was
    /// still missing every field two later sections had added months
    /// earlier, so an editor validating against it flagged a valid case as
    /// invalid. That is the documentation half of S13.4.1's defect, and this
    /// is the test that stops it recurring.
    ///
    /// Line endings are normalised because git may check the file out with
    /// CRLF; nothing else is.
    #[test]
    fn the_shipped_schema_is_the_generated_one() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/schema/case-1.json");
        let shipped = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
        let norm = |s: &str| s.replace("\r\n", "\n").trim_end().to_string();
        assert_eq!(
            norm(&shipped),
            norm(&emit_schema()),
            "docs/schema/case-1.json has drifted from emit_schema(); regenerate it"
        );
    }

    /// SPEC-LIT §122.6: `physics.compressible` lowers onto §122.1's gas
    /// exactly, the two compressible presets lower to their §126.2 and
    /// §126.6 types at the stated free stream, and every refusal names what
    /// it refuses.
    #[test]
    fn jsonc_compressible_lowers() {
        use crate::compressible::thermo::{PerfectGas, Viscosity};
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);

        const GAS: &str = r#""compressible": {
            "gamma": 1.4, "W": 0.0289647, "cp": 1004.692579691832,
            "viscosity": { "model": "sutherland", "As": 1.458e-6, "Ts": 110.4 },
            "pOperating": 1e5
        }"#;
        const PATCHES: &str = r#"[
            { "match": "xa", "kind": "supersonicInlet",
              "freestream": { "U": [694.4, 0, 0], "p": 0.0, "T": 300.0 } },
            { "match": "xb", "kind": "farfield",
              "freestream": { "U": [347.2, 1.5, 0], "p": -250.0, "T": 288.15 } },
            { "match": ".*", "kind": "wall" }
        ]"#;
        let text = |physics_extra: &str, patches: &str, initial_t: &str| {
            format!(
                r#"{{
                "name": "compressibleTest",
                "mesh": {{
                    "kind": "cartesian",
                    "bounds": {{ "min": [0,0,0], "max": [1,1,1] }},
                    "cells": [4, 6, 8],
                    "boundaries": {{
                        "xmin": "xa", "xmax": "xb", "ymin": "ya",
                        "ymax": "yb", "zmin": "za", "zmax": "zb"
                    }}
                }},
                "physics": {{
                    "gravity": [0,0,0],
                    "fluid": {{ "nu": 1e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }},
                    "buoyancy": "densityRatio"{physics_extra}
                }},
                "patches": {patches},
                "initial": {{ "U": [0,0,0], "p": 0.0{initial_t} }},
                "numerics": {{
                    "algorithm": {{ "kind": "SIMPLE" }},
                    "ddt": "steadyState",
                    "div": {{ "default": "Gauss upwind" }},
                    "grad": "Gauss linear",
                    "laplacian": {{ "snGrad": "corrected", "nonOrthogonalCorrectors": 0 }},
                    "solvers": []
                }},
                "run": {{ "endTime": 1.0, "deltaT": 1.0 }}
            }}"#
            )
        };
        let lower = |t: String| read_case_jsonc_str(&t, "compressibleTest").and_then(|c| c.lower());
        let gas_block = format!(",\n{GAS}");
        let t300 = ", \"T\": 300.0";

        let l = lower(text(&gas_block, PATCHES, t300)).expect("the compressible case lowers");
        let gas = l.compressible.expect("physics.compressible lowers to a gas");
        assert_eq!(
            gas,
            PerfectGas {
                gamma: 1.4,
                w: 0.0289647,
                pr: 0.71,
                pr_t: 0.85,
                viscosity: Viscosity::Sutherland { a_s: 1.458e-6, t_s: 110.4 },
                p_op: 1e5,
            }
        );
        assert_eq!(gas, PerfectGas::air(1e5));

        // §126.2: everything fixedValue at the stated state.
        let u = &l.u_field.boundary["xa"];
        assert_eq!(u.type_name, "fixedValue");
        assert_eq!(u.value_v, vec![Vec3::new(694.4 as Scalar, 0.0, 0.0)]);
        let p = &l.p_field.boundary["xa"];
        assert_eq!((p.type_name.as_str(), p.value.clone()), ("fixedValue", vec![0.0 as Scalar]));
        let tf = l.t_field.as_ref().expect("initial.T is given");
        assert_eq!(tf.boundary["xa"].type_name, "fixedValue");
        assert_eq!(tf.boundary["xa"].value, vec![300.0 as Scalar]);

        // §126.6: characteristicFarfield on all three, carrying u_o, p_o, T_o.
        let u = &l.u_field.boundary["xb"];
        assert_eq!(u.type_name, "characteristicFarfield");
        assert_eq!(u.value_v, vec![Vec3::new(347.2 as Scalar, 1.5 as Scalar, 0.0)]);
        assert_eq!(l.p_field.boundary["xb"].type_name, "characteristicFarfield");
        assert_eq!(l.p_field.boundary["xb"].value, vec![-250.0 as Scalar]);
        assert_eq!(tf.boundary["xb"].type_name, "characteristicFarfield");
        assert_eq!(tf.boundary["xb"].value, vec![288.15 as Scalar]);
        // An ordinary wall is untouched by the presets.
        assert_eq!(l.u_field.boundary["ya"].type_name, "noSlip");

        // Constant viscosity with its Pr, and no stated cp.
        let const_gas = r#",
        "compressible": { "gamma": 1.3, "W": 0.044, "Pr": 0.75,
            "viscosity": { "model": "const", "mu": 1.5e-5 }, "pOperating": 101325 }"#;
        let g = lower(text(const_gas, PATCHES, t300)).unwrap().compressible.unwrap();
        assert_eq!(g.viscosity, Viscosity::Constant { mu: 1.5e-5 });
        assert_eq!((g.gamma, g.w, g.pr, g.p_op), (1.3, 0.044, 0.75, 101325.0));

        // A case without the block lowers to no gas.
        let walls = r#"[ { "match": ".*", "kind": "wall" } ]"#;
        assert!(lower(text("", walls, "")).unwrap().compressible.is_none());

        let refused = |physics_extra: &str, patches: &str, initial_t: &str, needle: &str| {
            let msg = match lower(text(physics_extra, patches, initial_t)) {
                Ok(_) => panic!("expected a refusal naming {needle}"),
                Err(e) => e.to_string(),
            };
            assert!(msg.contains(needle), "expected the message to name {needle}: {msg}");
        };
        // §122.1: a stated cp off (122.5) by more than 1e-6 relative.
        refused(&gas_block.replace("1004.692579691832", "1006"), PATCHES, t300, "physics.compressible.cp");
        // Unknown keys, by their path and name.
        refused(&gas_block.replace("\"gamma\"", "\"Prt\": 0.9, \"gamma\""), PATCHES, t300, "Prt");
        refused(&gas_block.replace("\"Ts\": 110.4", "\"Ts\": 110.4, \"mu\": 1"), PATCHES, t300, "mu");
        refused(&gas_block.replace("sutherland", "janaf"), PATCHES, t300, "janaf");
        // §122.2: pOperating has no default.
        refused(&gas_block.replace(",\n            \"pOperating\": 1e5", ""), PATCHES, t300, "pOperating");
        // validate(): gamma at or below 1.
        refused(&gas_block.replace("1.4", "1.0"), walls, t300, "gamma");
        // The presets need the gas, a freestream, and no U/p/T of their own.
        refused("", PATCHES, t300, "physics.compressible");
        refused(&gas_block, &PATCHES.replace(r#""freestream": { "U": [694.4, 0, 0], "p": 0.0, "T": 300.0 }"#, r#""p": { "type": "zeroGradient" }"#), t300, "\"p\"");
        refused(&gas_block, r#"[ { "match": "xb", "kind": "farfield" }, { "match": ".*", "kind": "wall" } ]"#, t300, "freestream");
        refused(&gas_block, r#"[ { "match": ".*", "kind": "wall", "freestream": { "U": [0,0,0], "p": 0, "T": 300 } } ]"#, t300, "freestream");
        refused(&gas_block, &PATCHES.replace("\"T\": 288.15", "\"T\": 0"), t300, "freestream");
        // A compressible case states initial.T.
        refused(&gas_block, walls, "", "initial.T");
    }

    #[test]
    fn schema_documents_the_grading_block() {
        let text = emit_schema();
        assert!(text.contains("\"grading\""), "schema missing grading: {text}");
        assert!(text.contains("\"twoSided\""), "schema missing twoSided: {text}");
        assert!(text.contains("\"expansion\""), "schema missing expansion: {text}");
    }

    // ------------------------------------------------------------------
    //  SPEC-LIT 119.3: the `wedge` constraint kind, and the 119.0 mesh
    // ------------------------------------------------------------------

    const WEDGE_CATCH_ALL: &str =
        r#"[ { "match": "(back|front)", "kind": "wedge" }, { "match": ".*", "kind": "wall" } ]"#;

    /// SPEC-LIT 119.3's JSON example, completed to a full case, with the
    /// numbers the tests vary as parameters. `angle: None` is no
    /// `mesh.wedge` block at all. Parsed through
    /// [`read_case_jsonc_str`], so no temp file is involved.
    fn wedge_case(
        x_bounds: (f64, f64),
        cells: [u32; 3],
        y_bounds: (f64, f64),
        angle: Option<f64>,
        mesh_extra: &str,
        patches: &str,
        case_extra: &str,
        with_t: bool,
    ) -> Result<JsonCase> {
        let wedge_block = match angle {
            Some(a) => format!(r#""wedge": {{ "angle": {a} }},"#),
            None => String::new(),
        };
        let t_entry = if with_t { r#", "T": 300.0"# } else { "" };
        let text = format!(
            r#"{{
                "name": "wedgeTest",
                "mesh": {{
                    "kind": "cartesian",
                    "bounds": {{ "min": [{}, {}, 0], "max": [{}, {}, 1] }},
                    "cells": [{}, {}, {}],
                    {wedge_block}
                    "boundaries": {{
                        "xmin": "axis", "xmax": "wall", "ymin": "back",
                        "ymax": "front", "zmin": "inlet", "zmax": "outlet"
                    }}{mesh_extra}
                }},
                "physics": {{
                    "gravity": [0,0,0],
                    "fluid": {{ "nu": 0.01, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }},
                    "buoyancy": "densityRatio"
                }},
                "patches": {patches},
                "initial": {{ "U": [0,0,0], "p": 0.0{t_entry} }},
                "numerics": {{
                    "algorithm": {{ "kind": "SIMPLE" }},
                    "ddt": "steadyState",
                    "div": {{ "default": "Gauss upwind" }},
                    "grad": "Gauss linear",
                    "laplacian": {{ "snGrad": "corrected", "nonOrthogonalCorrectors": 0 }},
                    "solvers": []
                }},
                "run": {{ "endTime": 1.0, "deltaT": 1.0 }}{case_extra}
            }}"#,
            x_bounds.0, y_bounds.0, x_bounds.1, y_bounds.1, cells[0], cells[1], cells[2]
        );
        read_case_jsonc_str(&text, "119.3 wedge test case")
    }

    /// The refusal message of a case 119.3 must refuse.
    fn wedge_refusal(case: Result<JsonCase>) -> String {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        match case.and_then(|c| c.lower()) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected lower() to refuse"),
        }
    }

    /// SPEC-LIT 119.3: the JSON example completed to a full case lowers onto
    /// the 119.0 mesh - the pipe (bounds x 0..0.5, z 0..1, cells [8,1,4],
    /// angle 5) with the case's own boundary names, `axis` standing for no
    /// patch, the derived wedge on it, and geometry bitwise the generator's
    /// own.
    #[test]
    fn a_wedge_case_lowers_to_the_119_0_mesh() {
        let case =
            wedge_case((0.0, 0.5), [8, 1, 4], (0.0, 0.0), Some(5.0), "", WEDGE_CATCH_ALL, "", false)
                .expect("parse");
        let lowered = case.lower().expect("lowers");

        let w = lowered.wedge.as_ref().expect("mesh.wedge lowers to Some");
        assert_eq!((w.r.lo, w.r.hi, w.r.n), (0.0, 0.5, 8));
        assert_eq!((w.z.lo, w.z.hi, w.z.n), (0.0, 1.0, 4));
        assert_eq!(w.theta_deg, 5.0);
        // The classes of xmin, xmax, zmin, zmax: the catch-all's wall (and
        // the generator ignores inner's type on a pipe anyway).
        assert_eq!(w.patch_type, ["wall", "wall", "wall", "wall"]);

        let hm = lowered.build_host_mesh().expect("the wedge mesh builds");
        assert_eq!(hm.n_cells, 32);
        let names: Vec<&str> = hm.patches.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, vec!["wall", "inlet", "outlet", "back", "front"]);
        assert_eq!(hm.patches[3].kind, crate::mesh::PatchKind::Wedge);
        assert_eq!(hm.patches[4].kind, crate::mesh::PatchKind::Wedge);
        let theta = hm.wedge.as_ref().expect("119.1's derivation ran").theta;
        assert!(
            (theta - 5f64.to_radians()).abs() <= 1e-12,
            "theta {theta} != {}",
            5f64.to_radians()
        );

        // Bitwise the generator's own mesh: centres and volumes.
        let eq = crate::blockgen::WedgeSpec {
            r: GradedAxis { lo: 0.0, hi: 0.5, n: 8, ..GradedAxis::default() },
            z: GradedAxis { lo: 0.0, hi: 1.0, n: 4, ..GradedAxis::default() },
            theta_deg: 5.0,
            patch_type: crate::blockgen::WedgeSpec::default().patch_type,
        };
        let want = crate::blockgen::build_wedge_mesh(&eq).expect("builds");
        let (g, gw) = (hm.geom64(), want.geom64());
        assert_eq!(g.v.len(), gw.v.len());
        for (i, (a, b)) in g.v.iter().zip(gw.v.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "volume of cell {i}");
        }
        for (i, (a, b)) in g.c.iter().zip(gw.c.iter()).enumerate() {
            assert_eq!(a.x.to_bits(), b.x.to_bits(), "centre x of cell {i}");
            assert_eq!(a.y.to_bits(), b.y.to_bits(), "centre y of cell {i}");
            assert_eq!(a.z.to_bits(), b.z.to_bits(), "centre z of cell {i}");
        }

        // A pipe has no axis patch, so no lowered field carries an entry
        // under the xmin name.
        assert!(!lowered.u_field.boundary.contains_key("axis"), "{:?}", lowered.u_field.boundary.keys());
        assert!(!lowered.p_field.boundary.contains_key("axis"));
    }

    /// SPEC-LIT 119.3: an annulus (`bounds.min[0] = 1`) has a real inner
    /// wall - six patches, the first named as `xmin` names it.
    #[test]
    fn a_wedge_annulus_keeps_its_inner_patch() {
        let case =
            wedge_case((1.0, 2.0), [8, 1, 4], (0.0, 0.0), Some(5.0), "", WEDGE_CATCH_ALL, "", false)
                .expect("parse");
        let lowered = case.lower().expect("lowers");
        let w = lowered.wedge.as_ref().expect("Some");
        assert_eq!(w.r.lo, 1.0);
        assert_eq!(w.patch_type[0], "wall", "xmin's class lands on inner");

        let hm = lowered.build_host_mesh().expect("builds");
        assert_eq!(hm.patches.len(), 6);
        // The first patch is the inner wall, named as `xmin` names it - and
        // the wedge pair still closes the list.
        assert_eq!(hm.patches[0].name, "axis");
        let names: Vec<&str> = hm.patches.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, vec!["axis", "wall", "inlet", "outlet", "back", "front"]);
    }

    /// SPEC-LIT 119.3, first bullet: a `wedge` rule carrying a per-field
    /// condition is refused, naming the field - and the lowered fields of a
    /// clean wedge case carry the constraint's own type name on the two
    /// sides, turbulence fields included.
    #[test]
    fn a_wedge_rule_is_a_constraint() {
        let with_u = wedge_case(
            (0.0, 0.5),
                    [8, 1, 4],
            (0.0, 0.0),
            Some(5.0),
            "",
            r#"[ { "match": "(back|front)", "kind": "wedge", "U": { "type": "zeroGradient" } },
                { "match": ".*", "kind": "wall" } ]"#,
            "",
            false,
        )
        .expect("parse");
        let err = wedge_refusal(Ok(with_u));
        assert!(err.contains('U'), "{err}");
        assert!(err.contains("wedge"), "{err}");

        let case =
            wedge_case((0.0, 0.5), [8, 1, 4], (0.0, 0.0), Some(5.0), "", WEDGE_CATCH_ALL, "", true)
                .expect("parse");
        let lowered = case.lower().expect("lowers");
        for side in ["back", "front"] {
            let u = lowered.u_field.boundary.get(side).unwrap_or_else(|| panic!("no U {side}"));
            assert_eq!(u.type_name, "wedge", "U on {side}");
            let p = lowered.p_field.boundary.get(side).unwrap_or_else(|| panic!("no p {side}"));
            assert_eq!(p.type_name, "wedge", "p on {side}");
            let t = lowered
                .t_field
                .as_ref()
                .expect("the case solves T")
                .boundary
                .get(side)
                .unwrap_or_else(|| panic!("no T {side}"));
            assert_eq!(t.type_name, "wedge", "T on {side}");
        }
    }

    /// SPEC-LIT 119.3's refusal list: every entry names its JSON path and
    /// this section. One sub-case per bullet - the eight path groups, with
    /// the angle at 0, 180, -1 and NaN and both y-bounds variants.
    #[test]
    fn every_wedge_refusal_names_its_path() {
        // (label, case, path)
        let cases: Vec<(&str, Result<JsonCase>, &str)> = vec![
            // A `wedge` rule on a mesh WITHOUT `mesh.wedge`.
            (
                "wedge rule without mesh.wedge",
                wedge_case((0.0, 0.5), [8, 1, 4], (0.0, 0.0), None, "", WEDGE_CATCH_ALL, "", false),
                "mesh.boundaries.ymin",
            ),
            // With the block, xmin may not resolve to one.
            (
                "wedge rule on xmin",
                wedge_case(
                    (0.0, 0.5),
                    [8, 1, 4],
                    (0.0, 0.0),
                    Some(5.0),
                    "",
                    r#"[ { "match": "axis", "kind": "wedge" },
                        { "match": "(back|front)", "kind": "wedge" },
                        { "match": ".*", "kind": "wall" } ]"#,
                    "",
                    false,
                ),
                "mesh.boundaries.xmin",
            ),
            // ... and ymin/ymax must BOTH resolve to one.
            (
                "ymin not a wedge rule",
                wedge_case(
                    (0.0, 0.5),
                    [8, 1, 4],
                    (0.0, 0.0),
                    Some(5.0),
                    "",
                    r#"[ { "match": ".*", "kind": "wall" } ]"#,
                    "",
                    false,
                ),
                "mesh.boundaries.ymin",
            ),
            (
                "ymax not a wedge rule",
                wedge_case(
                    (0.0, 0.5),
                    [8, 1, 4],
                    (0.0, 0.0),
                    Some(5.0),
                    "",
                    r#"[ { "match": "back", "kind": "wedge" },
                        { "match": ".*", "kind": "wall" } ]"#,
                    "",
                    false,
                ),
                "mesh.boundaries.ymax",
            ),
            (
                "cells[1] = 2",
                wedge_case((0.0, 0.5), [8, 2, 4], (0.0, 0.0), Some(5.0), "", WEDGE_CATCH_ALL, "", false),
                "mesh.cells[1]",
            ),
            (
                "bounds min y 0.1",
                wedge_case((0.0, 0.5), [8, 1, 4], (0.1, 0.0), Some(5.0), "", WEDGE_CATCH_ALL, "", false),
                "mesh.bounds",
            ),
            (
                "bounds max y -0.1",
                wedge_case((0.0, 0.5), [8, 1, 4], (0.0, -0.1), Some(5.0), "", WEDGE_CATCH_ALL, "", false),
                "mesh.bounds",
            ),
            (
                "bounds min x -0.5",
                wedge_case((-0.5, 0.5), [8, 1, 4], (0.0, 0.0), Some(5.0), "", WEDGE_CATCH_ALL, "", false),
                "mesh.bounds",
            ),
            (
                "angle 0",
                wedge_case((0.0, 0.5), [8, 1, 4], (0.0, 0.0), Some(0.0), "", WEDGE_CATCH_ALL, "", false),
                "mesh.wedge.angle",
            ),
            (
                "angle 180",
                wedge_case((0.0, 0.5), [8, 1, 4], (0.0, 0.0), Some(180.0), "", WEDGE_CATCH_ALL, "", false),
                "mesh.wedge.angle",
            ),
            (
                "angle -1",
                wedge_case((0.0, 0.5), [8, 1, 4], (0.0, 0.0), Some(-1.0), "", WEDGE_CATCH_ALL, "", false),
                "mesh.wedge.angle",
            ),
            // JSON cannot spell NaN or inf, so the two non-finite angles are
            // written onto the parsed tree - the refusal lives in
            // `build_block`, which `lower` runs on whatever tree it holds.
            {
                let mut c = wedge_case(
                    (0.0, 0.5),
                    [8, 1, 4],
                    (0.0, 0.0),
                    Some(5.0),
                    "",
                    WEDGE_CATCH_ALL,
                    "",
                    false,
                )
                .expect("parse");
                c.mesh.wedge = Some(JsonWedge { angle: f64::NAN });
                ("angle NaN", Ok(c), "mesh.wedge.angle")
            },
            {
                let mut c = wedge_case(
                    (0.0, 0.5),
                    [8, 1, 4],
                    (0.0, 0.0),
                    Some(5.0),
                    "",
                    WEDGE_CATCH_ALL,
                    "",
                    false,
                )
                .expect("parse");
                c.mesh.wedge = Some(JsonWedge { angle: f64::INFINITY });
                ("angle inf", Ok(c), "mesh.wedge.angle")
            },
            (
                "a region window",
                wedge_case(
                    (0.0, 0.5),
                    [8, 1, 4],
                    (0.0, 0.0),
                    Some(5.0),
                    r#", "regions": [ { "on": "zmin", "name": "win",
                        "shape": { "kind": "box", "min": [0,0,0], "max": [1,1,1] } } ]"#,
                    WEDGE_CATCH_ALL,
                    "",
                    false,
                ),
                "mesh.regions",
            ),
            (
                "a cyclic pair on x",
                wedge_case(
                    (0.0, 0.5),
                    [8, 1, 4],
                    (0.0, 0.0),
                    Some(5.0),
                    r#", "cyclic": [ { "a": "axis", "b": "wall", "transform": "translate" } ]"#,
                    WEDGE_CATCH_ALL,
                    "",
                    false,
                ),
                "mesh.cyclic",
            ),
            (
                "a cyclic pair on y",
                wedge_case(
                    (0.0, 0.5),
                    [8, 1, 4],
                    (0.0, 0.0),
                    Some(5.0),
                    r#", "cyclic": [ { "a": "back", "b": "front", "transform": "translate" } ]"#,
                    WEDGE_CATCH_ALL,
                    "",
                    false,
                ),
                "mesh.cyclic",
            ),
            (
                "a motion block",
                wedge_case(
                    (0.0, 0.5),
                    [8, 1, 4],
                    (0.0, 0.0),
                    Some(5.0),
                    "",
                    WEDGE_CATCH_ALL,
                    r#", "motion": { "patches": [] }"#,
                    false,
                ),
                "motion",
            ),
        ];
        assert!(cases.len() >= 12);
        for (label, case, path) in cases {
            let err = wedge_refusal(case);
            assert!(err.contains(path), "{label}: no path {path} in {err}");
            assert!(err.contains("119.3"), "{label}: no section in {err}");
        }
    }

    /// SPEC-LIT 119.3: a cyclic pair on `zmin`/`zmax` is 119.0's own
    /// zmin/zmax pair - it lowers onto the WedgeSpec's `"cyclic"` types and
    /// the mesh builds with the pair wired both ways.
    #[test]
    fn a_z_cyclic_pair_on_a_wedge_is_the_119_0_pair() {
        let case = wedge_case(
            (0.0, 0.5),
                    [8, 1, 4],
            (0.0, 0.0),
            Some(5.0),
            r#", "cyclic": [ { "a": "inlet", "b": "outlet", "transform": "translate" } ]"#,
            WEDGE_CATCH_ALL,
            "",
            false,
        )
        .expect("parse");
        let lowered = case.lower().expect("lowers");
        let w = lowered.wedge.as_ref().expect("Some");
        assert_eq!(w.patch_type[2], "cyclic");
        assert_eq!(w.patch_type[3], "cyclic");

        let hm = lowered.build_host_mesh().expect("builds");
        let names: Vec<&str> = hm.patches.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, vec!["wall", "inlet", "outlet", "back", "front"]);
        assert_eq!(hm.patches[1].kind, crate::mesh::PatchKind::Cyclic);
        assert_eq!(hm.patches[2].kind, crate::mesh::PatchKind::Cyclic);
        assert_eq!(hm.patches[1].nbr_patch, Some(2));
        assert_eq!(hm.patches[2].nbr_patch, Some(1));
    }

    /// A case without `mesh.wedge` lowers exactly as before: `wedge` is
    /// `None`, and `build_host_mesh` is `blockgen::build_mesh(&block)` bit
    /// for bit in cell count, centres and volumes.
    #[test]
    fn a_case_without_mesh_wedge_lowers_as_before() {
        let case = minimal_case_with_mesh("");
        let lowered = case.lower().expect("lowers");
        assert!(lowered.wedge.is_none());

        let hm = lowered.build_host_mesh().expect("builds");
        let want = crate::blockgen::build_mesh(&lowered.block).expect("builds");
        assert_eq!(hm.n_cells, want.n_cells);
        let (g, gw) = (hm.geom64(), want.geom64());
        assert_eq!(g.v.len(), gw.v.len());
        for (i, (a, b)) in g.v.iter().zip(gw.v.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "volume of cell {i}");
        }
        for (i, (a, b)) in g.c.iter().zip(gw.c.iter()).enumerate() {
            assert_eq!(a.x.to_bits(), b.x.to_bits(), "centre x of cell {i}");
            assert_eq!(a.y.to_bits(), b.y.to_bits(), "centre y of cell {i}");
            assert_eq!(a.z.to_bits(), b.z.to_bits(), "centre z of cell {i}");
        }
    }

    /// The emitted schema carries the new kind and the new block: `wedge`
    /// among the patch kinds, and the `JsonWedge` definition with `angle`.
    #[test]
    fn schema_names_the_wedge_kind_and_the_wedge_block() {
        let text = emit_schema();
        assert!(text.contains("\"wedge\""), "schema missing the wedge kind: {text}");
        assert!(text.contains("JsonWedge"), "schema missing JsonWedge: {text}");
        assert!(
            text.contains("\"angle\""),
            "schema missing the angle entry: {text}"
        );
    }

    // ------------------------------------------------------------------
    //  SPEC-LIT §29.1: wallTreatment presets (route b, JSONC)
    // ------------------------------------------------------------------


    fn plume_case() -> JsonCase {
        let jsonc_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../cases/plume.jsonc");
        read_case_jsonc(&jsonc_path).expect("cases/plume.jsonc should parse")
    }

    /// The wall rule in `cases/plume.jsonc` (`{"match": ".*", "kind": "wall"}`)
    /// carries explicit k/epsilon/omega/nut of its own; the preset tests want
    /// to see what the CASE DEFAULT (or a patch's own `treatment`) expands to
    /// instead, so this clears them.
    fn wall_rule_mut(case: &mut JsonCase) -> &mut JsonPatchRule {
        case.patches
            .iter_mut()
            .find(|r| r.kind == PatchPresetKind::Wall)
            .expect("plume.jsonc has a wall rule")
    }

    fn clear_explicit_turbulence(rule: &mut JsonPatchRule) {
        rule.k = None;
        rule.epsilon = None;
        rule.omega = None;
        rule.nut = None;
    }

    /// Any patch name the `".*"` wall rule governs - every wall-kind field's
    /// boundary map carries the same row for it since none of the rules
    /// carry a per-patch override in these tests.
    fn a_wall_patch_name(lowered: &LoweredCase) -> String {
        mesh_patch_names(&lowered.block)
            .into_iter()
            .find(|n| resolve_patch_rule(&lowered.patch_rules, n).unwrap().kind == PatchPresetKind::Wall)
            .expect("plume.jsonc has at least one wall patch")
    }

    /// `case.lower()`, with the turbulence model switched to `laminar` first
    /// when `wt` is `LowRe` - `plume_case()`'s own model is `kEpsilon`, and
    /// SPEC-LIT §32's second finding
    /// (`crate::io::case::validate_low_re_wall_treatment`) correctly refuses
    /// `lowRe` under it: no model this solver implements is valid at `lowRe`
    /// today (that gate has its own tests, below). The tests using this
    /// helper are exercising a DIFFERENT thing, the PRESET'S ROW SHAPE
    /// (SPEC-LIT §29.1's table) - a purely mechanical string expansion that
    /// does not depend on which model is named - so they sidestep the gate
    /// by naming the one model it always leaves alone (`laminar`, `nu_t = 0`
    /// regardless of wall treatment) rather than by substituting the row
    /// away with `-permissive`, which would defeat the point of the test.
    fn lower_permitting_low_re(mut case: JsonCase, wt: WallTreatmentKind) -> LoweredCase {
        if wt == WallTreatmentKind::LowRe {
            case.turbulence.as_mut().unwrap().model = "laminar".to_string();
        }
        case.lower().unwrap_or_else(|e| panic!("{wt:?} should lower: {e}"))
    }

    /// Each preset expands to exactly its row - SPEC-LIT §29.1's table,
    /// string-level, through the JSONC lowering path.
    #[test]
    fn each_preset_expands_to_exactly_its_row_through_jsonc() {
        for (wt, nut_want, k_want, eps_want, omega_want) in [
            (WallTreatmentKind::Standard, "nutkWallFunction", "kqRWallFunction", "epsilonWallFunction", "omegaWallFunction"),
            (WallTreatmentKind::Spalding, "nutUWallFunction", "kqRWallFunction", "epsilonWallFunction", "omegaWallFunction"),
            (WallTreatmentKind::Rough, "nutkRoughWallFunction", "kqRWallFunction", "epsilonWallFunction", "omegaWallFunction"),
            (WallTreatmentKind::LowRe, "nutLowReWallFunction", "kLowReWallFunction", "fixedValue", "zeroGradient"),
        ] {
            let mut case = plume_case();
            case.turbulence.as_mut().unwrap().wall_treatment = wt;
            {
                let r = wall_rule_mut(&mut case);
                clear_explicit_turbulence(r);
                if wt == WallTreatmentKind::Rough {
                    r.ks = Some(0.001);
                }
            }
            let lowered = lower_permitting_low_re(case, wt);
            let p = a_wall_patch_name(&lowered);

            let ty = |f: &Option<LoweredScalarField>| f.as_ref().unwrap().boundary[&p].type_name.clone();
            assert_eq!(ty(&lowered.nut_field), nut_want, "{wt:?} nut");
            assert_eq!(ty(&lowered.k_field), k_want, "{wt:?} k");
            assert_eq!(ty(&lowered.epsilon_field), eps_want, "{wt:?} epsilon");
            assert_eq!(ty(&lowered.omega_field), omega_want, "{wt:?} omega");
        }
    }

    /// §29.3 through T's own row: every preset except `lowRe` defaults `T` on
    /// a wall to `thermalWallFunction`; `lowRe` stays adiabatic.
    #[test]
    fn thermal_wall_function_follows_the_same_row_except_low_re() {
        for (wt, want) in [
            (WallTreatmentKind::Standard, "thermalWallFunction"),
            (WallTreatmentKind::Spalding, "thermalWallFunction"),
            (WallTreatmentKind::Rough, "thermalWallFunction"),
            (WallTreatmentKind::LowRe, "zeroGradient"),
        ] {
            let mut case = plume_case();
            case.turbulence.as_mut().unwrap().wall_treatment = wt;
            {
                let r = wall_rule_mut(&mut case);
                clear_explicit_turbulence(r);
                r.t = None;
                if wt == WallTreatmentKind::Rough {
                    r.ks = Some(0.001);
                }
            }
            let lowered = lower_permitting_low_re(case, wt);
            let p = a_wall_patch_name(&lowered);
            assert_eq!(lowered.t_field.unwrap().boundary[&p].type_name, want, "{wt:?}");
        }
    }

    /// The gap `thermal_wall_function_follows_the_same_row_except_low_re`
    /// does NOT cover: that row's auto-completion never has a wall
    /// temperature of its own, so a wall left to the case default gets
    /// whatever the neighbour cell reads (fine for an adiabatic-ish floor,
    /// useless for a genuinely HOT wall). `ScalarBc::ThermalWallFunction`
    /// exists so a case can name `T_w` explicitly - highest precedence,
    /// SPEC-LIT §29.1's table - and this is the round trip: the type stays
    /// `thermalWallFunction` (not demoted to plain `fixedValue`, the way an
    /// explicit `ScalarBc::FixedValue` deliberately would be) and the value
    /// written is exactly the `T_w` given, on every wall-treatment row.
    #[test]
    fn explicit_thermal_wall_function_carries_its_own_t_w() {
        for wt in [
            WallTreatmentKind::Standard,
            WallTreatmentKind::Spalding,
            WallTreatmentKind::Rough,
            WallTreatmentKind::LowRe,
        ] {
            let mut case = plume_case();
            case.turbulence.as_mut().unwrap().wall_treatment = wt;
            {
                let r = wall_rule_mut(&mut case);
                clear_explicit_turbulence(r);
                r.t = Some(ScalarBc::ThermalWallFunction { value: 400.0 });
                if wt == WallTreatmentKind::Rough {
                    r.ks = Some(0.001);
                }
            }
            let lowered = lower_permitting_low_re(case, wt);
            let p = a_wall_patch_name(&lowered);
            let t = lowered.t_field.unwrap();
            assert_eq!(t.boundary[&p].type_name, "thermalWallFunction", "{wt:?}");
            assert_eq!(t.boundary[&p].value, vec![400.0 as Scalar], "{wt:?}");
        }
    }

    /// SPEC-LIT §32.2's fixed-flux wall, through JSONC: the type stays
    /// `fixedFluxTemperature` (not folded into `thermalWallFunction` or
    /// `fixedGradient`) and `q` round-trips through `PatchFieldSpec::extra`
    /// exactly as `Ks`/`Cs` already do for the rough-wall condition - on
    /// every wall-treatment row, `lowRe` included, since SPEC-LIT §32.2's own
    /// point is that this ONE condition is exact on both a wall-function and
    /// a resolved mesh.
    #[test]
    fn fixed_flux_temperature_carries_its_own_q_through_jsonc() {
        for wt in [
            WallTreatmentKind::Standard,
            WallTreatmentKind::Spalding,
            WallTreatmentKind::Rough,
            WallTreatmentKind::LowRe,
        ] {
            let mut case = plume_case();
            case.turbulence.as_mut().unwrap().wall_treatment = wt;
            {
                let r = wall_rule_mut(&mut case);
                clear_explicit_turbulence(r);
                r.t = Some(ScalarBc::FixedFluxTemperature { q: 500.0 });
                if wt == WallTreatmentKind::Rough {
                    r.ks = Some(0.001);
                }
            }
            let lowered = lower_permitting_low_re(case, wt);
            let p = a_wall_patch_name(&lowered);
            let t = lowered.t_field.unwrap();
            assert_eq!(t.boundary[&p].type_name, "fixedFluxTemperature", "{wt:?}");
            let q: f64 = t.boundary[&p].extra["q"].parse().unwrap();
            assert!((q - 500.0).abs() < 1e-9, "{wt:?}: q = {q}");
        }
    }

    /// `rough` needs `Ks` - naming it, whether the treatment came from the
    /// case default or a patch's own `treatment` override.
    #[test]
    fn rough_without_ks_through_jsonc_is_an_error_naming_it() {
        let mut case = plume_case();
        case.turbulence.as_mut().unwrap().wall_treatment = WallTreatmentKind::Rough;
        clear_explicit_turbulence(wall_rule_mut(&mut case));
        let err = match case.lower() {
            Err(e) => e,
            Ok(_) => panic!("rough with no Ks must be refused"),
        };
        assert!(err.to_string().contains("Ks"), "{err}");
    }

    /// SPEC-LIT §32's second finding, wired into the JSONC lowering path:
    /// `wallTreatment lowRe` under `plume_case()`'s own `kEpsilon` (a
    /// high-Reynolds-number closure with no near-wall damping) is refused in
    /// strict mode, naming the model - not a mesh problem, `lowRe` itself is
    /// invalid under this model at any resolution.
    #[test]
    fn lowre_wall_treatment_under_kepsilon_is_refused_naming_the_model() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);

        let mut case = plume_case();
        case.turbulence.as_mut().unwrap().wall_treatment = WallTreatmentKind::LowRe;
        clear_explicit_turbulence(wall_rule_mut(&mut case));
        let err = match case.lower() {
            Err(e) => e,
            Ok(_) => panic!("lowRe under kEpsilon must be refused"),
        };
        let s = err.to_string();
        assert!(s.contains("kEpsilon"), "{s}");
        assert!(s.contains("standard"), "{s}");
    }

    /// The other direction of the same gate: `-permissive` substitutes
    /// `standard` (the full wall-function row) and the case lowers - `nut`
    /// on the wall ends up `nutkWallFunction`, not `nutLowReWallFunction`.
    #[test]
    fn permissive_substitutes_standard_for_lowre_under_kepsilon() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::reset_warnings();
        crate::io::contract::set_permissive(true);

        let mut case = plume_case();
        case.turbulence.as_mut().unwrap().wall_treatment = WallTreatmentKind::LowRe;
        clear_explicit_turbulence(wall_rule_mut(&mut case));
        let lowered = case.lower().expect("-permissive resolves it");
        let p = a_wall_patch_name(&lowered);
        assert_eq!(
            lowered.nut_field.unwrap().boundary[&p].type_name,
            "nutkWallFunction",
            "-permissive must substitute the standard row, not leave lowRe in place"
        );

        crate::io::contract::set_permissive(false);
    }

    /// Precedence: an explicit `nutUWallFunction` on one patch wins on that
    /// patch only, even though the case default is `standard`.
    #[test]
    fn explicit_nutu_under_a_standard_default_wins_on_its_own_patch_only() {
        let mut case = plume_case();
        // Case default stays `standard` (the file names none).
        assert_eq!(case.turbulence.as_ref().unwrap().wall_treatment, WallTreatmentKind::Standard);

        // Split the wall rule into two: an explicit override on one named
        // patch, the untouched catch-all everywhere else.
        let wall_idx = case
            .patches
            .iter()
            .position(|r| r.kind == PatchPresetKind::Wall)
            .unwrap();
        let mut overridden = case.patches[wall_idx].clone();
        overridden.pattern = "floor".to_string();
        overridden.nut = Some(TurbBc::NutUWallFunction { value: 0.0 });
        case.patches.insert(wall_idx, overridden);

        let lowered = case.lower().expect("should lower");
        assert_eq!(
            lowered.nut_field.as_ref().unwrap().boundary["floor"].type_name,
            "nutUWallFunction",
            "the override must win on its own patch"
        );
        // Every other wall patch keeps the case default's row, untouched by
        // the override on `floor`.
        let other = a_wall_patch_name(&lowered);
        assert_ne!(other, "floor");
        assert_eq!(
            lowered.nut_field.as_ref().unwrap().boundary[&other].type_name,
            "nutkWallFunction"
        );
    }

    /// The consistency contract, wired into the JSONC path: an explicit
    /// `nutLowReWallFunction` on one patch, left to inherit `epsilon` from a
    /// `standard` case default, is SPEC-LIT §29.1's own contradiction and is
    /// refused naming both types.
    #[test]
    fn jsonc_wall_row_contradiction_is_refused() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);

        let mut case = plume_case();
        {
            // `k` agrees with `nut` (both `lowRe`); `epsilon`/`omega` fall to
            // the case default (`standard`, `*WallFunction`) and disagree -
            // the exact contradiction SPEC-LIT §29.1 names.
            let r = wall_rule_mut(&mut case);
            r.nut = Some(TurbBc::NutLowReWallFunction { value: 0.0 });
            r.k = Some(TurbBc::KLowReWallFunction { value: 0.0 });
            r.epsilon = None;
            r.omega = None;
        }
        let err = match case.lower() {
            Err(e) => e,
            Ok(_) => panic!("nutLowRe + epsilonWallFunction must be refused"),
        };
        let msg = err.to_string();
        assert!(msg.contains("nutLowReWallFunction"), "{msg}");
        assert!(msg.contains("epsilonWallFunction"), "{msg}");
    }

    /// `-permissive` resolves the same contradiction to the `lowRe` row and
    /// prints the substitution, rather than refusing the case outright.
    #[test]
    fn jsonc_wall_row_contradiction_is_resolved_under_permissive() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::reset_warnings();
        crate::io::contract::set_permissive(true);

        let mut case = plume_case();
        {
            let r = wall_rule_mut(&mut case);
            r.nut = Some(TurbBc::NutLowReWallFunction { value: 0.0 });
            r.k = Some(TurbBc::KLowReWallFunction { value: 0.0 });
            r.epsilon = None;
            r.omega = None;
        }
        let lowered = case.lower().expect("-permissive resolves it");
        let p = a_wall_patch_name(&lowered);
        assert_eq!(
            lowered.epsilon_field.unwrap().boundary[&p].type_name,
            "fixedValue",
            "epsilon must be corrected to the row nut implied"
        );

        crate::io::contract::set_permissive(false);
    }

    /// The schema names all four presets - deliverable 4 of SPEC-LIT §29.1's
    /// JSONC route.
    #[test]
    fn schema_names_the_four_wall_treatment_presets() {
        let text = emit_schema();
        for name in ["standard", "spalding", "rough", "lowRe"] {
            assert!(text.contains(&format!("\"{name}\"")), "schema missing {name}: {text}");
        }
    }

    #[test]
    fn ordered_patch_resolution_is_first_match_not_best_match() {
        let rules = vec![
            JsonPatchRule {
                pattern: "inlet".to_string(),
                kind: PatchPresetKind::Inlet,
                u: Some(VectorBc::FixedValue { value: [0.0, 0.0, 1.0] }),
                p: None,
                t: None,
                turbulence: None,
                k: None,
                epsilon: None,
                omega: None,
                nut: None,
                nu_tilda: None,
                gamma: None,
                re_thetat: None,
                wall_treatment: None,
                ks: None,
                cs: None,
                freestream: None,
                alpha: None,
            },
            JsonPatchRule {
                pattern: ".*".to_string(),
                kind: PatchPresetKind::Wall,
                u: None,
                p: None,
                t: None,
                turbulence: None,
                k: None,
                epsilon: None,
                omega: None,
                nut: None,
                nu_tilda: None,
                gamma: None,
                re_thetat: None,
                wall_treatment: None,
                ks: None,
                cs: None,
                freestream: None,
                alpha: None,
            },
        ];

        // "inlet" matches BOTH the exact rule and the catch-all; the first
        // rule in file order must win.
        let r = resolve_patch_rule(&rules, "inlet").unwrap();
        assert_eq!(r.kind, PatchPresetKind::Inlet);

        // Anything else only matches the catch-all.
        let r = resolve_patch_rule(&rules, "floor").unwrap();
        assert_eq!(r.kind, PatchPresetKind::Wall);

        // Swap the order: now the catch-all governs "inlet" too, because it
        // comes first in the file.
        let mut swapped = rules;
        swapped.swap(0, 1);
        let r = resolve_patch_rule(&swapped, "inlet").unwrap();
        assert_eq!(r.kind, PatchPresetKind::Wall);
    }

    #[test]
    fn unknown_key_error_names_the_json_path() {
        let text = r#"{
            "name": "bad",
            "mesh": {
                "kind": "cartesian",
                "bounds": { "min": [0,0,0], "max": [1,1,1] },
                "cells": [1,1,1],
                "boundaries": {
                    "xmin": "a", "xmax": "a", "ymin": "a",
                    "ymax": "a", "zmin": "a", "zmax": "a"
                },
                "regions": []
            },
            "physics": {
                "gravity": [0,0,0],
                "fluid": { "nu": 1e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 },
                "buoyancy": "densityRatio"
            },
            "patches": [
                { "match": ".*", "kind": "wall", "bogusField": 1 }
            ],
            "initial": { "U": [0,0,0], "p": 0.0 },
            "numerics": {
                "algorithm": { "kind": "SIMPLE" },
                "ddt": "steadyState",
                "div": { "default": "Gauss upwind" },
                "grad": "Gauss linear",
                "laplacian": { "snGrad": "corrected", "nonOrthogonalCorrectors": 0 },
                "solvers": []
            },
            "run": { "endTime": 1.0, "deltaT": 1.0 }
        }"#;

        let path = std::env::temp_dir().join("case_json_unknown_key_test.jsonc");
        std::fs::write(&path, text).unwrap();
        let err = read_case_jsonc(&path).unwrap_err().to_string();
        let _ = std::fs::remove_file(&path);

        // The JSON path names exactly where the bad key is, not just that one
        // exists somewhere in the file.
        assert!(err.contains("patches[0]"), "{err}");
        assert!(err.contains("bogusField"), "{err}");
    }

    #[test]
    fn schema_uses_one_of_const_for_bc_types() {
        let text = emit_schema();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();

        // schemars renders a `#[serde(tag = "type")]` enum as a `oneOf` whose
        // branches each pin the tag with `const` - the machine-checkable half
        // of "the schema documents every BC type this solver accepts".
        assert!(text.contains("oneOf"), "schema should contain oneOf: {text}");
        assert!(text.contains("\"const\""), "schema should contain const discriminators");
        assert!(text.contains("fixedValue"));
        assert!(text.contains("inletOutlet"));
        assert!(text.contains("zeroGradient"));

        // The schema is a real object, not an empty shell.
        assert!(value.get("$defs").is_some() || value.get("definitions").is_some());
    }

    #[test]
    fn schema_writes_to_docs_schema_directory() {
        let out_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/schema");
        std::fs::create_dir_all(&out_dir).expect("create docs/schema");
        let out_path = out_dir.join("case-1.json");
        crate::io::write_atomically(&out_path, emit_schema().as_bytes())
            .expect("write docs/schema/case-1.json");
        assert!(out_path.exists());
    }

    #[test]
    fn f64_round_trips_exactly() {
        let case = read_case_jsonc(&example_path()).unwrap();
        let original = case.physics.fluid.nu;
        assert_eq!(original, 1.5e-5);

        let text = serde_json::to_string(&case).unwrap();
        let back: JsonCase = serde_json::from_str(&text).unwrap();
        assert_eq!(back.physics.fluid.nu, original);
        assert_eq!(back.physics.fluid.nu.to_bits(), original.to_bits());

        // The mesh bounds carry a mix of the exact-decimal and
        // not-exactly-representable kind of f64 this test exists to catch.
        assert_eq!(back.mesh.bounds.min[0], case.mesh.bounds.min[0]);
        assert_eq!(back.mesh.bounds.min[0].to_bits(), case.mesh.bounds.min[0].to_bits());
    }
    /// `"kind": "LES"` must reach the LES branch of the selector - the
    /// schema advertised it while the lowering dropped it, so a Deardorff
    /// case was answered with "needs `simulationType LES;`", a setting the
    /// JSONC format does not spell.
    #[test]
    fn jsonc_kind_les_routes_to_the_les_selector() {
        let mut case = minimal_case_with_mesh("");
        case.turbulence = Some(JsonTurbulence {
            kind: TurbulenceKind::Les,
            model: "Deardorff".to_string(),
            wall_functions: JsonWallFunctions { kappa: 0.41, e: 9.8 },
            wall_treatment: WallTreatmentKind::Standard,
            coeffs: Default::default(),
        });
        case.initial.nut = Some(0.0);
        let lowered = case.lower().expect("lowers");
        let mut cc = lowered.to_case_controls();
        // A pure LES needs a time scheme (SPEC-LIT §30.2, T20-TRB-01).
        cc.turb.steady = false;
        let sel = crate::models::registry::select_turbulence_model(&cc)
            .expect("selects without the simulationType complaint");
        assert!(
            format!("{sel:?}").contains("Deardorff"),
            "expected the Deardorff LES selection, got {sel:?}"
        );

        // And the RAS route is untouched: the same case with kind RAS +
        // kOmegaSST still selects SST through model_name.
        let mut ras = minimal_case_with_mesh("");
        ras.turbulence = Some(JsonTurbulence {
            kind: TurbulenceKind::Ras,
            model: "kOmegaSST".to_string(),
            wall_functions: JsonWallFunctions { kappa: 0.41, e: 9.8 },
            wall_treatment: WallTreatmentKind::Standard,
            coeffs: Default::default(),
        });
        let cc2 = ras.lower().expect("lowers").to_case_controls();
        let sel2 = crate::models::registry::select_turbulence_model(&cc2)
            .expect("RAS route");
        assert!(format!("{sel2:?}").contains("KOmegaSST"), "got {sel2:?}");
    }

    /// T-B7 (T20-TRB-04b, SPEC-LIT 162.5, D10): under `"kind": "LES"` a wall
    /// rule that states no `k` takes kEqn's resolved-wall row - `fixedValue
    /// 0` under `lowRe`, `zeroGradient` under `standard` - not the RAS
    /// `kLowReWallFunction`/`kqRWallFunction`.
    #[test]
    fn an_les_case_s_k_wall_preset_is_the_resolved_row() {
        for (wt, want) in [(WallTreatmentKind::LowRe, "fixedValue"), (WallTreatmentKind::Standard, "zeroGradient")] {
            let mut case = minimal_case_with_mesh("");
            case.turbulence = Some(JsonTurbulence {
                kind: TurbulenceKind::Les,
                model: "kEqn".to_string(),
                wall_functions: JsonWallFunctions { kappa: 0.41, e: 9.8 },
                wall_treatment: wt,
                coeffs: Default::default(),
            });
            case.initial.k = Some(1e-4);
            if wt == WallTreatmentKind::Standard {
                case.initial.nut = Some(0.0);
            }
            let lowered = case.lower().unwrap_or_else(|e| panic!("{wt:?}: {e}"));
            let k = lowered.k_field.as_ref().expect("initial.k lowers a k field");
            for (p, s) in &k.boundary {
                assert_eq!(s.type_name, want, "{wt:?} patch {p}");
                if want == "fixedValue" {
                    assert_eq!(s.value, vec![0.0 as Scalar], "{wt:?} patch {p}");
                }
            }
            println!("T-B7: {wt:?} -> k {want} on {} wall patches", k.boundary.len());
        }
    }

    /// [`minimal_case_with_mesh`] (six wall patches) under `kind`/`model` at
    /// `wt`, with `initial.nut` 0 - the T20-TRB-04c fixture.
    fn nut_case(kind: TurbulenceKind, model: &str, wt: WallTreatmentKind) -> JsonCase {
        let mut case = minimal_case_with_mesh("");
        case.turbulence = Some(JsonTurbulence {
            kind,
            model: model.to_string(),
            wall_functions: JsonWallFunctions { kappa: 0.41, e: 9.8 },
            wall_treatment: wt,
            coeffs: Default::default(),
        });
        case.initial.nut = Some(0.0);
        case
    }

    /// The lowered `nut` type on every patch, in patch-name order.
    fn nut_types(case: &JsonCase) -> Vec<(String, String)> {
        let lowered = case.lower().unwrap_or_else(|e| panic!("lowers: {e}"));
        let nut = lowered.nut_field.expect("initial.nut lowers a nut field");
        nut.boundary.iter().map(|(p, s)| (p.clone(), s.type_name.clone())).collect()
    }

    /// T20-TRB-04c T2 (SPEC-LIT §30.1, §162.7): under `"kind": "LES"` a wall
    /// rule without its own `nut` takes §30.1's row; `rough` is R-L1 before
    /// any `Ks` question; RAS is unchanged; no `initial.nut` beside a wall
    /// model is R-L3.
    #[test]
    fn an_les_case_s_nut_wall_preset_is_the_les_row() {
        use TurbulenceKind::{Les, Ras};
        use WallTreatmentKind::{LowRe, Rough, Spalding, Standard};
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        crate::io::contract::reset_warnings();
        let all = |v: &[(String, String)], want: &str| v.len() == 6 && v.iter().all(|(_, t)| t == want);
        // Rows.
        for (wt, want) in [
            (Standard, "wernerWengleWallFunction"),
            (Spalding, "wernerWengleWallFunction"),
            (LowRe, "nutLowReWallFunction"),
        ] {
            let got = nut_types(&nut_case(Les, "Smagorinsky", wt));
            println!("T2 rows: {wt:?} -> {got:?}");
            assert!(all(&got, want), "{wt:?}: {got:?}");
        }
        // Override: the rule's own treatment wins over the case's.
        let mut case = nut_case(Les, "Smagorinsky", LowRe);
        let mut first = case.patches[0].clone();
        first.pattern = "xa".to_string();
        first.wall_treatment = Some(Spalding);
        case.patches.insert(0, first);
        for (p, t) in nut_types(&case) {
            let want = if p == "xa" { "wernerWengleWallFunction" } else { "nutLowReWallFunction" };
            assert_eq!(t, want, "override: patch {p}");
        }
        // Rough, with and without Ks: R-L1, never the Ks text.
        for ks in [Some(1e-3), None] {
            let mut case = nut_case(Les, "Smagorinsky", Rough);
            case.patches[0].ks = ks;
            let msg = case.lower().err().expect("rough under LES is refused").to_string();
            println!("T2 R-L1 (Ks {ks:?}): {msg}");
            assert!(msg.contains("patches: rule \".*\" wallTreatment (turbulence.kind LES)"), "{msg}");
            assert!(msg.contains("rough") && msg.contains("wernerWengle"), "{msg}");
            assert!(!msg.contains("Ks"), "{msg}");
        }
        // RAS unchanged.
        for (wt, want) in [(Standard, "nutkWallFunction"), (Spalding, "nutUWallFunction")] {
            let got = nut_types(&nut_case(Ras, "kEpsilon", wt));
            assert!(all(&got, want), "RAS {wt:?}: {got:?}");
        }
        // A hybrid under "kind": "LES" runs the RAS wall route: unchanged.
        let got = nut_types(&nut_case(Les, "kOmegaSSTDDES", Standard));
        assert!(all(&got, "nutkWallFunction"), "hybrid: {got:?}");
        // R-L3: a wall model and no initial.nut.
        let mut case = nut_case(Les, "Smagorinsky", Standard);
        case.initial.nut = None;
        let msg = case.lower().err().expect("R-L3").to_string();
        println!("T2 R-L3: {msg}");
        assert_eq!(
            msg,
            "patches: rule \".*\" gives its walls wallTreatment \"standard\" (turbulence.kind LES), \
             a wall model that lives on nut's wall faces (SPEC-LIT 30.1), but the case states no \
             initial.nut, so no nut field is lowered and those walls would run with no wall model; \
             state initial.nut (0 is the usual start), or give the walls wallTreatment \"lowRe\" for \
             a resolved wall"
        );
        let mut case = nut_case(Les, "Smagorinsky", LowRe);
        case.initial.nut = None;
        assert!(case.lower().expect("lowRe without initial.nut lowers").nut_field.is_none());
    }

    /// T20-TRB-04c T3 (SPEC-LIT §30.1, §162.7): a rule's `nut` can name the
    /// LES wall model; it lowers as `nutkWallFunction` does, type then value.
    #[test]
    fn a_werner_wengle_rule_lowers_to_its_nut_condition() {
        let bc: TurbBc =
            serde_json::from_str(r#"{ "type": "wernerWengleWallFunction", "value": 0 }"#).expect("parses");
        let mut case = nut_case(TurbulenceKind::Les, "Smagorinsky", WallTreatmentKind::LowRe);
        case.patches[0].nut = Some(bc);
        let lowered = case.lower().expect("lowers");
        let nut = lowered.nut_field.expect("nut lowers");
        assert_eq!(nut.boundary.len(), 6);
        for (p, s) in &nut.boundary {
            assert_eq!(s.type_name, "wernerWengleWallFunction", "patch {p}");
            assert_eq!(s.value, vec![0.0 as Scalar], "patch {p}");
        }
        let e = serde_json::from_str::<TurbBc>(r#"{ "type": "wernerWengleWallFunction" }"#)
            .expect_err("value is required")
            .to_string();
        println!("T3 missing value: {e}");
        assert!(e.contains("value"), "{e}");
    }

    /// SPEC-LIT §57.10 guard 2 on a JSONC case (T20-TRB-02b, docs/17 A155):
    /// the hybrid is judged on the `div(phi,U)` entry its momentum equation
    /// runs - `numerics.div`'s own key, else its `default` - not on the empty
    /// `fvSchemes` a JSONC case lowers to.
    #[test]
    fn a_jsonc_hybrid_is_judged_on_its_own_div_phi_u() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let select = |div: &[(&str, &str)]| {
            let mut case = minimal_case_with_mesh("");
            case.turbulence = Some(JsonTurbulence {
                kind: TurbulenceKind::Les,
                model: "kOmegaSSTDDES".to_string(),
                wall_functions: JsonWallFunctions { kappa: 0.41, e: 9.8 },
                wall_treatment: WallTreatmentKind::Standard,
                coeffs: Default::default(),
            });
            case.numerics.div = div.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            let mut cc = case.lower().expect("lowers").to_case_controls();
            cc.turb.steady = false;
            crate::models::registry::select_turbulence_model(&cc)
        };
        // (a) a stated low-dissipation scheme, with an upwind `default` the
        // fallback cannot pass on by accident.
        let a = select(&[("default", "Gauss upwind"), ("div(phi,U)", "Gauss linear")]);
        match &a {
            Ok(sel) => assert_eq!(sel.model, crate::models::RasModel::HybridSst, "got {sel:?}"),
            Err(e) => panic!("(a) Gauss linear must select the hybrid, got: {e}"),
        }
        // (b) a stated upwind scheme is refused by guard 2.
        let b = select(&[("default", "Gauss linear"), ("div(phi,U)", "Gauss upwind")]);
        let e = b.expect_err("(b) Gauss upwind must be refused").to_string();
        assert!(e.contains("divSchemes/div(phi,U)"), "(b) got: {e}");
        // (c) no `div(phi,U)` key: the momentum equation's fallback, `default`.
        let c = select(&[("default", "Gauss linear")]);
        assert!(c.is_ok(), "(c) default Gauss linear must select, got: {:?}", c.err().map(|e| e.to_string()));
    }

    /// [`minimal_case_with_mesh`] under `kind`/`model` with `coeffs` stated.
    fn coeffs_case(kind: TurbulenceKind, model: &str, coeffs: &[(&str, f64)]) -> JsonCase {
        let mut case = minimal_case_with_mesh("");
        case.turbulence = Some(JsonTurbulence {
            kind,
            model: model.to_string(),
            wall_functions: JsonWallFunctions { kappa: 0.41, e: 9.8 },
            wall_treatment: WallTreatmentKind::Standard,
            coeffs: coeffs.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
        });
        case.initial.nut = Some(0.0);
        case
    }

    /// T-C5 (SPEC-LIT §134.8, §165.4): `turbulence.coeffs` lowers into
    /// `RAS/<model>Coeffs/<name>`, which `model_coeff` reads exactly as it
    /// reads an OpenFOAM-written dictionary; `laminar`, a name outside the
    /// model's row, and a non-finite value are each refused by name.
    #[test]
    fn turbulence_coeffs_lower_into_model_coeff() {
        use TurbulenceKind::Ras;
        let lowered = coeffs_case(Ras, "kEpsilon", &[("C1", 1.6)]).lower().expect("lowers");
        assert_eq!(lowered.turbulence_coeffs, vec![("C1".to_string(), 1.6)]);
        let cc = lowered.to_case_controls();
        assert_eq!(crate::io::case::model_coeff(&cc, "C1", 1.44), 1.6, "C1 read from the lowered dict");
        assert_eq!(crate::io::case::model_coeff(&cc, "C2", 1.92), 1.92, "C2 keeps its default");
        let sel = crate::models::registry::select_turbulence_model(&cc).expect("selects");
        assert!(format!("{sel:?}").contains("KEpsilon"), "still kEpsilon: {sel:?}");

        let lowered = coeffs_case(Ras, "kOmegaSST", &[("betaStar", 0.1)]).lower().expect("kOmegaSST lowers");
        let cc = lowered.to_case_controls();
        assert_eq!(crate::io::case::model_coeff(&cc, "betaStar", 0.09), 0.1);

        for (model, key, v) in [("laminar", "C1", 1.6), ("kEpsilon", "C4", 1.0), ("kEpsilon", "C1", f64::NAN)] {
            let err = coeffs_case(Ras, model, &[(key, v)])
                .lower()
                .err()
                .unwrap_or_else(|| panic!("{model} {key} = {v} must be refused"))
                .to_string();
            assert!(err.contains("turbulence.coeffs"), "{err}");
            println!("  [165.4] {model} {key}: refused: {err}");
        }
    }

    /// T-C2 (SPEC-LIT §165.4): the texts this format synthesised before
    /// T20-TRB-06b, byte for byte, and the two placements it added.
    #[test]
    fn synthesised_texts_are_unchanged_where_they_existed() {
        use TurbulenceKind::{Les, Ras};
        let lower = |kind, model: &str, coeffs: &[(&str, f64)]| {
            coeffs_case(kind, model, coeffs).lower().unwrap_or_else(|e| panic!("{model}: {e}"))
        };
        let text = |kind, model: &str, coeffs: &[(&str, f64)]| {
            lower(kind, model, coeffs).synthesise_momentum_transport()
        };
        assert_eq!(
            text(Ras, "kEpsilon", &[("C1", 1.6), ("Cmu", 0.1)]).as_deref(),
            Some(
                "simulationType RAS;\nRAS\n{\n    model kEpsilon;\n    kEpsilonCoeffs\n    {\n        \
                 C1 1.6;\n        Cmu 0.1;\n    }\n}\n"
            )
        );
        assert_eq!(
            text(Les, "WALE", &[]).as_deref(),
            Some("simulationType LES;\nLES { model WALE; }\n")
        );
        for model in ["kEpsilon", "kOmegaSST", "SpalartAllmaras"] {
            let l = lower(Ras, model, &[]);
            assert_eq!(l.synthesise_momentum_transport(), None);
            assert_eq!(
                format!("{:?}", l.to_case_controls().momentum_transport),
                format!("{:?}", crate::io::dict::FoamDict::default()),
                "{model}"
            );
        }

        assert_eq!(
            text(Ras, "SpalartAllmarras", &[("Cb1", 0.14), ("Cv1", 7.0)]).as_deref(),
            Some("simulationType RAS;\nRAS\n{\n    model SpalartAllmarras;\n    Cb1 0.14;\n    Cv1 7;\n}\n")
        );
        assert_eq!(
            text(Les, "kEqn", &[("Ce", 1.1), ("Ck", 0.1)]).as_deref(),
            Some("simulationType LES;\nLES { model kEqn; kEqnCoeffs { Ce 1.1; Ck 0.1; } }\n")
        );
    }

    /// T-C3 (SPEC-LIT §165.4): RC1 to RC5, each with its whole text.
    #[test]
    fn json_coefficient_refusals() {
        use TurbulenceKind::{Les, Ras};
        let rc1 = |kind: &str, model: &str| {
            format!(
                "turbulence.coeffs: coefficients are stated for the {kind} model \"{model}\", which \
                 has none this format carries - laminar, a hybrid (whose DES block is the dictionary \
                 format's) or a name outside the registries (SPEC-LIT §165.4)"
            )
        };
        let rc3 = |key: &str, model: &str, what: &str| {
            format!(
                "turbulence.coeffs: \"{key}\" under \"{model}\" is shared with the wall functions \
                 (SPEC-LIT 15.6), and this format does not carry it to them - {what} (SPEC-LIT §165.4)"
            )
        };
        let dict = "state it in a dictionary-format case, or leave the default";
        let walls = "set it in turbulence.wallFunctions";
        for (kind, model, coeffs, want) in [
            (Ras, "laminar", &[("C1", 1.6)][..], rc1("RAS", "laminar")),
            (Les, "kOmegaSSTDDES", &[("betaStar", 0.1)], rc1("LES", "kOmegaSSTDDES")),
            (Ras, "kepsilon", &[("C1", 1.6)], rc1("RAS", "kepsilon")),
            (Les, "kEpsilon", &[("C1", 1.6)], rc1("LES", "kEpsilon")),
            (
                Ras,
                "KEpsilon",
                &[("C4", 1.0)],
                "turbulence.coeffs: \"C4\" is not one of the kEpsilon coefficients this format carries \
                 (Cmu, C1, C2, C3, sigmak, sigmaEps, C3Buoyancy) (SPEC-LIT §165.4)"
                    .to_string(),
            ),
            (
                Ras,
                "kOmega2006",
                &[("beta", 0.07)],
                "turbulence.coeffs: \"beta\" is not one of the kOmega2006 coefficients this format \
                 carries (betaStar, beta0, gamma, alphaK, alphaOmega, sigmaDo, Clim) (SPEC-LIT §165.4)"
                    .to_string(),
            ),
            (
                Ras,
                "LaunderSharmaKE",
                &[("C3", 0.1)],
                "turbulence.coeffs: \"C3\" is not one of the LaunderSharmaKE coefficients this format \
                 carries (C1, C2, sigmak, sigmaEps, C3Buoyancy) (SPEC-LIT §165.4)"
                    .to_string(),
            ),
            (
                Ras,
                "kOmegaSST",
                &[("C3Buoyancy", 1.0)],
                "turbulence.coeffs: \"C3Buoyancy\" is not one of the kOmegaSST coefficients this format \
                 carries (sigmaK1, sigmaOmega1, gamma1, sigmaK2, sigmaOmega2, beta2, gamma2, betaStar, \
                 a1, b1, c1) (SPEC-LIT §165.4)"
                    .to_string(),
            ),
            (Ras, "kOmegaSST", &[("beta1", 0.07)], rc3("beta1", "kOmegaSST", dict)),
            (Ras, "RNGkEpsilon", &[("Cmu", 0.08)], rc3("Cmu", "RNGkEpsilon", dict)),
            (Ras, "SpalartAllmaras", &[("kappa", 0.4)], rc3("kappa", "SpalartAllmaras", walls)),
            (Ras, "realizableKE", &[("E", 9.0)], rc3("E", "realizableKE", walls)),
            (
                Ras,
                "kOmegaSST",
                &[("a1", f64::NAN)],
                "turbulence.coeffs: a1 = NaN is not a finite coefficient (SPEC-LIT §165.4)".to_string(),
            ),
            (
                Les,
                "Deardorff",
                &[("Ck", 0.1), ("Cd", 0.1)],
                "turbulence.coeffs: \"Ck\" and \"Cd\" name the same Deardorff coefficient; state one \
                 (SPEC-LIT §165.4)"
                    .to_string(),
            ),
        ] {
            let e = match coeffs_case(kind, model, coeffs).lower() {
                Ok(_) => panic!("{model} {coeffs:?} must be refused"),
                Err(e) => e.to_string(),
            };
            println!("T-C3 {model} {coeffs:?}: {e}");
            assert!(e.contains(&want), "{model} {coeffs:?}: wanted {want:?}, got {e:?}");
        }
        assert!(coeffs_case(Ras, "kEpsilon", &[("Cmu", 0.1)]).lower().is_ok());
    }

    // ------------------------------------------------------------------
    //  SPEC-LIT §31.3: the transient/algorithm contract, JSONC side
    // ------------------------------------------------------------------

    /// The exact shape a shipped transient case had: `endTime > 0`,
    /// `ddt` not `steadyState`, and `numerics.algorithm.kind` still `SIMPLE`.
    #[test]
    fn a_transient_jsonc_case_naming_simple_is_a_lower_error() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);

        let mut case = minimal_case_with_mesh("");
        case.numerics.ddt = "Euler".to_string();
        case.run.end_time = 20.0;
        case.run.delta_t = 0.01;
        // numerics.algorithm.kind is already Simple from minimal_case_with_mesh.

        let err = case.lower().err().expect("transient + SIMPLE must be rejected").to_string();
        assert!(err.contains("SIMPLE"), "{err}");
        assert!(err.contains("PISO"), "{err}");
        assert!(err.contains("PIMPLE"), "{err}");
        assert!(err.contains("-permissive"), "{err}");
    }

    /// The same mismatch from the other side: `steadyState` naming `PISO`.
    #[test]
    fn a_steady_jsonc_case_naming_piso_is_a_lower_error() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);

        let mut case = minimal_case_with_mesh("");
        case.numerics.algorithm.kind = AlgorithmKind::Piso;
        // ddt stays "steadyState" from minimal_case_with_mesh.

        let err = case.lower().err().expect("steady + PISO must be rejected").to_string();
        assert!(err.contains("PISO"), "{err}");
        assert!(err.contains("SIMPLE"), "{err}");
        assert!(err.contains("-permissive"), "{err}");
    }

    /// `-permissive` substitutes `PIMPLE` with one outer corrector, and the
    /// case still lowers.
    #[test]
    fn permissive_substitutes_pimple_and_the_jsonc_case_still_lowers() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(true);

        let mut case = minimal_case_with_mesh("");
        case.numerics.ddt = "Euler".to_string();
        case.run.end_time = 20.0;
        case.run.delta_t = 0.01;

        let lowered = case.lower().expect("-permissive must not fail");
        assert_eq!(lowered.algorithm.dict, "PIMPLE");
        assert_eq!(lowered.algorithm.n_outer_correctors, 1);

        crate::io::contract::set_permissive(false);
    }

    /// A transient case naming `PIMPLE` (the shape that fixed
    /// shape) lowers cleanly - the contract does not reject the combination
    /// it exists to require.
    #[test]
    fn a_transient_jsonc_case_naming_pimple_lowers_cleanly() {
        let mut case = minimal_case_with_mesh("");
        case.numerics.algorithm.kind = AlgorithmKind::Pimple;
        case.numerics.algorithm.outer_correctors = Some(1);
        case.numerics.ddt = "Euler".to_string();
        case.run.end_time = 20.0;
        case.run.delta_t = 0.01;

        let lowered = case.lower().expect("transient + PIMPLE must lower");
        assert_eq!(lowered.algorithm.dict, "PIMPLE");
    }

    /// **SPEC-LIT §13.4.** A setting this format does not define is refused,
    /// and the refusal survives `-permissive`.
    ///
    /// `deny_unknown_fields` is on every struct in this tree, so the answer
    /// to an entry that is not in the format is serde's own - the name that
    /// was written, beside the list of names that exist - and
    /// [`serde_path_to_error`] adds WHERE in the document it sat. There is
    /// nothing for `-permissive` to waive: this is not an `io::contract`
    /// note but a read that could not produce a case at all.
    #[test]
    fn a_setting_this_format_does_not_define_is_refused() {
        let _g = crate::io::contract::permissive_test_guard();
        // ON. There is still no way through: the document did not parse.
        crate::io::contract::set_permissive(true);

        let base = std::fs::read_to_string(example_path()).expect("read the example case");
        let mut got: Vec<(&str, Option<String>)> = Vec::new();
        for (entry, insert, after) in [
            ("physics", r#""thermodynamics": { "model": "idealGas" },"#, "\"physics\": {"),
            ("initial", r#""Z": 0.0,"#, "\"initial\": {"),
            ("mesh", r#""refinement": 2,"#, "\"mesh\": {"),
        ] {
            let at = base.find(after).expect("the example case must have the block");
            let mut text = base.clone();
            text.insert_str(at + after.len(), insert);
            got.push((
                entry,
                read_case_jsonc_str(&text, "fixture").err().map(|e| e.to_string()),
            ));
        }
        // Process-wide: restore before an assertion can panic and leave a
        // later strict-mode test observing it.
        crate::io::contract::set_permissive(false);

        for (entry, e) in got {
            let e = e.unwrap_or_else(|| panic!("an unknown entry under {entry} was read"));
            assert!(e.contains("unknown field"), "the refusal must say what went wrong: {e}");
            assert!(e.contains(entry), "the refusal must name WHERE it sat: {e}");
        }
        // And the example case itself, unmodified, is read - or every
        // assertion above would pass for the wrong reason.
        read_case_jsonc_str(&base, "fixture").expect("the example case must still read");
    }

    /// SPEC-LIT §31.3's regression: every `.jsonc` case this project ships
    /// must pass the contract - a shipped transient case used not to.
    #[test]
    fn every_shipped_jsonc_case_passes_the_transient_algorithm_contract() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);

        let cases_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../cases");
        let entries = std::fs::read_dir(&cases_dir)
            .unwrap_or_else(|e| panic!("{}: {e}", cases_dir.display()));

        let mut checked = 0usize;
        for entry in entries {
            let path = entry.expect("dir entry").path();
            // SPEC-LIT §47.14: a `*.cht.jsonc` is a MULTI-REGION CONDUCTION
            // case (`crate::io::case_cht`), a different document with no
            // `physics`, no `U` and no algorithm at all. It is not this
            // reader's to lower, and its own shipped-case scan is
            // `io::case_cht::tests::every_shipped_cht_case_lowers`.
            if path.file_name().and_then(|f| f.to_str()).is_some_and(|f| f.ends_with(".cht.jsonc")) {
                continue;
            }
            // SPEC-LIT S55.6: and a `*.dc.jsonc` is a DATA-CENTRE ROOM case
            // (`crate::io::case_dc`) - again a different document, with its
            // own `room`, `fans`, `tiles` and `racks` blocks and no `physics`.
            // Its own shipped-case scan is
            // `io::case_dc::tests::the_base_case_lowers`, which reads
            // `cases/coldAisle.dc.jsonc` and lowers it.
            if path.file_name().and_then(|f| f.to_str()).is_some_and(|f| f.ends_with(".dc.jsonc")) {
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) == Some("jsonc") {
                let case = read_case_jsonc(&path)
                    .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                // STRICT mode, with nothing excepted. Two cases used to be
                // retried under `-permissive` here because they named
                // `wallTreatment lowRe` with `kEpsilon`, which SPEC-LIT §33
                // refuses; they have since been retired to `cases/retired/`
                // (SPEC-LIT §13.4.3), which this walk does not descend into.
                // The escape hatch went with them, so this test now says what
                // `cases/README.md` says: every `.jsonc` at the top level of
                // `cases/` lowers cleanly as shipped. A new case that does not
                // fails here rather than in a licensee's fresh clone.
                case.lower().unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                checked += 1;
            }
        }
        assert!(
            checked >= 4,
            "expected several .jsonc cases under {}, found {checked}",
            cases_dir.display()
        );
    }

    /// T20-TRB-02b (docs/17 B21): the three shipped twins state the
    /// literature inflow - T3A's `k = 3/2 (Tu U)^2`, `omega = k/(11.90 nu)`,
    /// `gamma = 1` and `ReThetat = re_thetat_inlet(Tu)` (SPEC-LIT 88.10,
    /// 89.2), and SA's `nuTilda = 3 nu` (Spalart & Rumsey 2007, the TMR's) -
    /// and each lowers under the strict contract.
    #[test]
    fn the_shipped_transition_and_sa_cases_state_the_literature_inflow() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../cases");
        let read = |f: &str| {
            let p = dir.join(f);
            let c = read_case_jsonc(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            let l = c.lower().unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            (c, l)
        };
        let rel = |a: f64, b: f64| ((a - b) / b).abs();
        let (tu, u, nu) = (5.855_f64, 1.0_f64, 5e-6_f64);
        let k0 = 1.5 * (0.01 * tu * u).powi(2);
        let omega0 = k0 / (11.90 * nu);
        let ret0 = crate::models::transition::re_thetat_inlet(tu as Scalar) as f64;
        let ret_tol = if cfg!(feature = "single") { 1e-5 } else { 1e-12 };
        for (file, lm) in [("t3aPlateLM.jsonc", true), ("t3aPlateGamma.jsonc", false)] {
            let (c, l) = read(file);
            assert_eq!(c.physics.fluid.nu, nu, "{file}");
            let i = &c.initial;
            assert!(rel(i.k.expect("k"), k0) < 1e-12, "{file}: k {:?} vs {k0}", i.k);
            assert!(rel(i.omega.expect("omega"), omega0) < 1e-12, "{file}: omega {:?} vs {omega0}", i.omega);
            assert_eq!(i.gamma, Some(1.0), "{file}");
            assert!(l.gamma_field.is_some(), "{file}: gamma lowers");
            if lm {
                let r = i.re_thetat.expect("ReThetat");
                assert!(rel(r, ret0) < ret_tol, "{file}: ReThetat {r} vs {ret0}");
                assert!(l.re_thetat_field.is_some(), "{file}: ReThetat lowers");
            } else {
                assert!(i.re_thetat.is_none() && l.re_thetat_field.is_none(), "{file}");
            }
            assert!(i.nu_tilda.is_none(), "{file}");
        }
        let (c, l) = read("zpgPlateSA.jsonc");
        let nu_sa = c.physics.fluid.nu;
        assert_eq!(nu_sa, 2e-7);
        let nt = c.initial.nu_tilda.expect("nuTilda");
        assert!(rel(nt, 3.0 * nu_sa) < 1e-12, "zpgPlateSA: nuTilda {nt} vs {}", 3.0 * nu_sa);
        assert!(l.nu_tilda_field.is_some() && l.nut_field.is_some());
        assert!(c.initial.k.is_none() && c.initial.omega.is_none());
    }

    // ---- SPEC-LIT §18/§31.1: sources[] --------------------------------------

    /// [`minimal_case_with_mesh`], with a top-level `sources` array spliced
    /// in - the momentum-source tests need one and no other helper here
    /// takes arbitrary top-level JSON.
    fn minimal_case_with_sources(sources_json: &str) -> Result<JsonCase> {
        let text = format!(
            r#"{{
                "name": "sourcesTest",
                "mesh": {{
                    "kind": "cartesian",
                    "bounds": {{ "min": [0,0,0], "max": [1,1,1] }},
                    "cells": [4, 6, 8],
                    "boundaries": {{
                        "xmin": "xa", "xmax": "xb", "ymin": "ya",
                        "ymax": "yb", "zmin": "za", "zmax": "zb"
                    }}
                }},
                "physics": {{
                    "gravity": [0,0,0],
                    "fluid": {{ "nu": 1e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }},
                    "buoyancy": "densityRatio"
                }},
                "patches": [ {{ "match": ".*", "kind": "wall" }} ],
                "initial": {{ "U": [0,0,0], "p": 0.0 }},
                "numerics": {{
                    "algorithm": {{ "kind": "SIMPLE" }},
                    "ddt": "steadyState",
                    "div": {{ "default": "Gauss upwind" }},
                    "grad": "Gauss linear",
                    "laplacian": {{ "snGrad": "corrected", "nonOrthogonalCorrectors": 0 }},
                    "solvers": []
                }},
                "run": {{ "endTime": 1.0, "deltaT": 1.0 }},
                "sources": [{sources_json}]
            }}"#
        );
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "case_json_sources_test_{}_{n}.jsonc",
            std::process::id()
        ));
        std::fs::write(&path, text).unwrap();
        let case = read_case_jsonc(&path);
        let _ = std::fs::remove_file(&path);
        case
    }

    /// SPEC-LIT §37.4 through the JSONC route, end to end: the entry is
    /// recognised, absent means `constant`, and an unrecognised spelling comes
    /// back as a §13.4 error NAMING the alternatives rather than as serde's
    /// "unknown variant" - which is why it is a `String` in [`JsonFluid`] and
    /// not an enum.
    #[test]
    fn the_prt_model_lowers_and_an_unknown_spelling_names_the_alternatives() {
        let _g = crate::io::contract::permissive_test_guard();

        fn case_with_fluid(fluid: &str) -> Result<JsonCase> {
            let text = format!(
                r#"{{
                    "name": "prtModelTest",
                    "mesh": {{
                        "kind": "cartesian",
                        "bounds": {{ "min": [0,0,0], "max": [1,1,1] }},
                        "cells": [4, 6, 8],
                        "boundaries": {{
                            "xmin": "xa", "xmax": "xb", "ymin": "ya",
                            "ymax": "yb", "zmin": "za", "zmax": "zb"
                        }}
                    }},
                    "physics": {{
                        "gravity": [0,0,0],
                        "fluid": {fluid},
                        "buoyancy": "densityRatio"
                    }},
                    "patches": [ {{ "match": ".*", "kind": "wall" }} ],
                    "initial": {{ "U": [0,0,0], "p": 0.0 }},
                    "numerics": {{
                        "algorithm": {{ "kind": "SIMPLE" }},
                        "ddt": "steadyState",
                        "div": {{ "default": "Gauss upwind" }},
                        "grad": "Gauss linear",
                        "laplacian": {{ "snGrad": "corrected", "nonOrthogonalCorrectors": 0 }},
                        "solvers": []
                    }},
                    "run": {{ "endTime": 1.0, "deltaT": 1.0 }}
                }}"#
            );
            static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("case_json_prt_test_{}_{n}.jsonc", std::process::id()));
            std::fs::write(&path, text).unwrap();
            let case = read_case_jsonc(&path);
            let _ = std::fs::remove_file(&path);
            case
        }

        // Absent: `constant`, which is what every case written before S37 means.
        let plain = case_with_fluid(r#"{ "nu": 1e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }"#)
            .expect("parses")
            .lower()
            .expect("lowers");
        assert_eq!(plain.prt_model, PrtModel::Constant);

        // Named: selected.
        let kc = case_with_fluid(
            r#"{ "nu": 1e-5, "Pr": 0.71, "Prt": 0.85, "PrtModel": "KaysCrawford", "TRef": 293.15 }"#,
        )
        .expect("parses")
        .lower()
        .expect("lowers");
        assert_eq!(kc.prt_model, PrtModel::KaysCrawford);

        // Misspelled: a S13.4 error, naming the entry, the value and the menu.
        let case = case_with_fluid(
            r#"{ "nu": 1e-5, "Pr": 0.71, "Prt": 0.85, "PrtModel": "kaysCrawfordJischa", "TRef": 293.15 }"#,
        )
        .expect("parses");
        let err = match case.lower() {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected lower() to refuse an unknown PrtModel"),
        };
        assert!(err.contains("physics.fluid.PrtModel"), "{err}");
        assert!(err.contains("kaysCrawfordJischa"), "{err}");
        assert!(err.contains("constant") && err.contains("KaysCrawford"), "{err}");
    }

    /// No `sources` key at all lowers to an empty list - every case this
    /// reader has ever built before this feature existed.
    #[test]
    fn a_case_with_no_sources_key_lowers_to_an_empty_list() {
        let case = minimal_case_with_mesh("");
        let lowered = case.lower().expect("lower");
        assert!(lowered.sources.is_empty());
    }

    /// A `momentumSource` on `U` lowers to exactly the
    /// [`crate::sources::SourceSpec`] the OpenFOAM `constant/fvSources`
    /// `momentumSource`/`selection all` route would build - one registry,
    /// two ways in.
    #[test]
    fn a_momentum_source_lowers_to_a_whole_domain_body_force() {
        let case = minimal_case_with_sources(
            r#"{ "type": "momentumSource", "field": "U", "bodyForce": [3.9, 0.0, -1.5] }"#,
        )
        .expect("parses");
        let lowered = case.lower().expect("a momentumSource on U must lower");
        assert_eq!(lowered.sources.len(), 1);
        let spec = &lowered.sources[0];
        assert_eq!(spec.field, "U");
        assert_eq!(spec.selector, crate::sources::CellSelector::All);
        match spec.term {
            Some(crate::sources::SourceTerm::BodyForce(b)) => {
                assert_eq!((b.x, b.y, b.z), (3.9, 0.0, -1.5));
            }
            other => panic!("expected SourceTerm::BodyForce, got {other:?}"),
        }
    }

    /// SPEC-LIT §18: a body force is a vector and only the momentum equation
    /// has a direction for it to point in - `field` names anything else is a
    /// §13.4 error, not a silent no-op.
    #[test]
    fn a_momentum_source_naming_a_field_other_than_u_is_an_error() {
        let case = minimal_case_with_sources(
            r#"{ "type": "momentumSource", "field": "T", "bodyForce": [1.0, 0.0, 0.0] }"#,
        )
        .expect("parses");
        let err = match case.lower() {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected lower() to fail for field \"T\""),
        };
        assert!(err.contains("\"T\""), "{err}");
    }

    /// SPEC-LIT §35.1's own worked example: `{"type": "thermostat", "target":
    /// 350.0, "tau": 0.02}` lowers to a `T`-field, whole-domain
    /// `SourceTerm::Thermostat` with both numbers preserved exactly.
    #[test]
    fn a_thermostat_lowers_to_a_whole_domain_t_source() {
        let case = minimal_case_with_sources(
            r#"{ "type": "thermostat", "target": 350.0, "tau": 0.02 }"#,
        )
        .expect("parses");
        let lowered = case.lower().expect("a thermostat must lower");
        assert_eq!(lowered.sources.len(), 1);
        let spec = &lowered.sources[0];
        assert_eq!(spec.field, "T");
        assert_eq!(spec.selector, crate::sources::CellSelector::All);
        match spec.term {
            Some(crate::sources::SourceTerm::Thermostat {
                target,
                tau,
                weighting,
                direction,
            }) => {
                assert_eq!(target, 350.0);
                assert_eq!(tau, Some(0.02));
                // SPEC-LIT §35.3.6: `weighting` omitted is `uniform`.
                assert_eq!(weighting, crate::sources::ThermostatWeighting::Uniform);
                assert_eq!(direction, None);
            }
            other => panic!("expected SourceTerm::Thermostat, got {other:?}"),
        }
    }

    /// `tau` is genuinely optional - SPEC-LIT §35.1's own default (the
    /// domain flow-through time) is resolved by the DRIVER, not the reader,
    /// so `None` here must survive the round trip rather than being filled
    /// in early.
    #[test]
    fn a_thermostat_without_tau_leaves_the_default_to_the_driver() {
        let case = minimal_case_with_sources(r#"{ "type": "thermostat", "target": 350.0 }"#)
            .expect("parses");
        let lowered = case.lower().expect("a thermostat without tau must lower");
        match lowered.sources[0].term {
            Some(crate::sources::SourceTerm::Thermostat { tau, .. }) => assert_eq!(tau, None),
            other => panic!("expected SourceTerm::Thermostat, got {other:?}"),
        }
    }

    /// A non-finite target is refused at `lower`, not left to fail deep
    /// inside the solver later (SPEC-LIT §13.4's shape: fail loudly, at the
    /// point the case said something impossible).
    #[test]
    fn a_thermostat_with_a_non_finite_target_is_an_error() {
        let case = minimal_case_with_sources(r#"{ "type": "thermostat", "target": 1e400 }"#);
        // `1e400` overflows `f64` at JSON parse time, exactly like the
        // existing `bodyForce` overflow test below.
        assert!(case.is_err() || case.unwrap().lower().is_err());
    }

    /// A `tau` of zero or negative is refused - SPEC-LIT §35.1's own
    /// relaxation time must be positive to mean anything.
    #[test]
    fn a_thermostat_with_a_non_positive_tau_is_an_error() {
        let case = minimal_case_with_sources(
            r#"{ "type": "thermostat", "target": 350.0, "tau": -1.0 }"#,
        )
        .expect("parses");
        let err = match case.lower() {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected lower() to fail for tau -1.0"),
        };
        assert!(err.contains("tau"), "{err}");
    }

    /// SPEC-LIT §35.3.7: the JSONC route carries `weighting` and
    /// `direction` through to the registry.
    #[test]
    fn a_mass_flux_thermostat_lowers_with_its_direction() {
        let case = minimal_case_with_sources(
            r#"{ "type": "thermostat", "target": 293.15, "tau": 0.02,
                 "weighting": "massFlux", "direction": [1, 0, 0] }"#,
        )
        .expect("parses");
        let lowered = case.lower().expect("a massFlux thermostat must lower");
        match lowered.sources[0].term {
            Some(crate::sources::SourceTerm::Thermostat {
                weighting,
                direction,
                ..
            }) => {
                assert_eq!(weighting, crate::sources::ThermostatWeighting::MassFlux);
                assert_eq!(direction, Some(crate::Vec3::new(1.0, 0.0, 0.0)));
            }
            other => panic!("expected SourceTerm::Thermostat, got {other:?}"),
        }
    }

    /// `direction` omitted stays `None` - SPEC-LIT §35.3.5 point 2 resolves
    /// it from the mesh's single cyclic pair, in the DRIVER, where a mesh
    /// exists.
    #[test]
    fn a_mass_flux_thermostat_may_leave_its_direction_to_the_mesh() {
        let case = minimal_case_with_sources(
            r#"{ "type": "thermostat", "target": 293.15, "weighting": "massFlux" }"#,
        )
        .expect("parses");
        let lowered = case.lower().expect("must lower");
        match lowered.sources[0].term {
            Some(crate::sources::SourceTerm::Thermostat {
                weighting,
                direction,
                ..
            }) => {
                assert_eq!(weighting, crate::sources::ThermostatWeighting::MassFlux);
                assert_eq!(direction, None);
            }
            other => panic!("expected SourceTerm::Thermostat, got {other:?}"),
        }
    }

    /// SPEC-LIT §13.4: a `weighting` this solver does not have is refused at
    /// `lower`, naming the two it does.
    #[test]
    fn an_unknown_thermostat_weighting_is_an_error() {
        let _g = crate::io::contract::permissive_test_guard();
        let case = minimal_case_with_sources(
            r#"{ "type": "thermostat", "target": 350.0, "weighting": "bulkVelocity" }"#,
        )
        .expect("parses");
        let err = match case.lower() {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected lower() to refuse an unknown weighting"),
        };
        assert!(err.contains("bulkVelocity"), "{err}");
        assert!(err.contains("uniform"), "{err}");
        assert!(err.contains("massFlux"), "{err}");
    }

    /// SPEC-LIT §35.3.5: `direction` alongside the default `uniform`
    /// weighting is refused - by `SourceTerm::validate`, which `build` runs
    /// once a mesh exists. The lowering itself records what the case said.
    #[test]
    fn a_direction_on_a_uniform_thermostat_is_refused() {
        let case = minimal_case_with_sources(
            r#"{ "type": "thermostat", "target": 350.0, "direction": [1, 0, 0] }"#,
        )
        .expect("parses");
        let lowered = case.lower().expect("lowers; the refusal is in validate");
        let err = lowered.sources[0]
            .term
            .expect("a term")
            .validate("thermostat0")
            .unwrap_err()
            .to_string();
        assert!(err.contains("uniform"), "{err}");
        assert!(err.contains("massFlux"), "{err}");
    }

    /// A `bodyForce` component past `f64`'s range is refused when the case
    /// is READ, before `lower` ever runs - this reader's own JSON number
    /// parsing already checks finiteness (see [`Self::f64_round_trips_exactly`]'s
    /// neighbourhood), so an out-of-range exponent such as `1e400` never
    /// reaches a `JsonSource` at all. This is the JSONC route's version of
    /// the same finiteness guard [`crate::sources::SourceTerm::validate`]
    /// makes for the OpenFOAM `constant/fvSources` route - caught one step
    /// earlier here, not skipped.
    #[test]
    fn an_out_of_range_body_force_component_is_refused_on_read() {
        let err = match minimal_case_with_sources(
            r#"{ "type": "momentumSource", "field": "U", "bodyForce": [1e400, 0.0, 0.0] }"#,
        ) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected read_case_jsonc to refuse an out-of-range bodyForce component"),
        };
        assert!(err.contains("finite"), "{err}");
    }

    /// A minimal six-patch case, with a `motion` block - or none - appended
    /// after the `"run"` object. The motion tests' fixture (SPEC-LIT 105.12);
    /// returns the read's `Result` so the refusal tests can match on it.
    fn motion_case(motion: &str) -> Result<JsonCase> {
        let text = format!(
            r#"{{
                "name": "motionTest",
                "mesh": {{
                    "kind": "cartesian",
                    "bounds": {{ "min": [0,0,0], "max": [1,1,1] }},
                    "cells": [4, 6, 8],
                    "boundaries": {{
                        "xmin": "xa", "xmax": "xb", "ymin": "ya",
                        "ymax": "yb", "zmin": "za", "zmax": "zb"
                    }}
                }},
                "physics": {{
                    "gravity": [0,0,0],
                    "fluid": {{ "nu": 1e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }},
                    "buoyancy": "densityRatio"
                }},
                "patches": [ {{ "match": ".*", "kind": "wall" }} ],
                "initial": {{ "U": [0,0,0], "p": 0.0 }},
                "numerics": {{
                    "algorithm": {{ "kind": "SIMPLE" }},
                    "ddt": "steadyState",
                    "div": {{ "default": "Gauss upwind" }},
                    "grad": "Gauss linear",
                    "laplacian": {{ "snGrad": "corrected", "nonOrthogonalCorrectors": 0 }},
                    "solvers": []
                }},
                "run": {{ "endTime": 1.0, "deltaT": 1.0 }}{motion}
            }}"#
        );
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "case_json_motion_test_{}_{n}.jsonc",
            std::process::id()
        ));
        std::fs::write(&path, text).unwrap();
        let r = read_case_jsonc(&path);
        let _ = std::fs::remove_file(&path);
        r
    }

    #[test]
    fn a_motion_block_lowers_to_its_rule_table() {
        let case = motion_case(
            r#", "motion": {
                "patches": [
                    { "patch": "xa", "rule": "fixed" },
                    { "patch": "xb", "rule": "move",
                      "law": { "kind": "linear", "velocity": [-0.5, 0, 0] } },
                    { "patch": "ya", "rule": "slide" },
                    { "patch": "yb", "rule": "slide" },
                    { "patch": "za", "rule": "slide" },
                    { "patch": "zb", "rule": "slide" }
                ],
                "walls": ["xb"]
            }"#,
        )
        .expect("the motion case should parse");
        let lowered = case.lower().expect("the motion case should lower");
        let Some(m) = &lowered.motion else {
            panic!("the motion block should lower to Some(LoweredMotion)");
        };
        let names: Vec<&str> = m.rules.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["xa", "xb", "ya", "yb", "za", "zb"], "file order");
        assert_eq!(
            m.rules[1].1,
            crate::mesh::motion::PatchMotion::Move(crate::mesh::motion::Displacement::Linear {
                velocity: Vec3::new(-0.5, 0.0, 0.0)
            })
        );
        assert_eq!(m.walls, vec!["xb".to_string()]);
        assert_eq!(m.rule_table().iter().map(|(n, _)| *n).collect::<Vec<_>>(), names);
        assert_eq!(m.wall_names(), vec!["xb"]);
    }

    #[test]
    fn a_case_without_motion_lowers_to_none_and_writes_no_motion_key() {
        let case = motion_case("").expect("the plain case should parse");
        assert!(
            case.lower().expect("the plain case should lower").motion.is_none(),
            "no motion block, no LoweredMotion"
        );
        let s = serde_json::to_string(&case).expect("serialise");
        assert!(!s.contains(r#""motion""#), "{s}");
    }

    #[test]
    fn a_motion_law_that_moves_nothing_or_has_no_period_is_refused_by_name() {
        let case = motion_case(
            r#", "motion": { "patches": [
                { "patch": "xa", "rule": "fixed" },
                { "patch": "xb", "rule": "move",
                  "law": { "kind": "sine", "amplitude": [0.2, 0, 0], "period": 0.0 } }
            ] }"#,
        )
        .expect("the zero-period case should parse");
        let e = match case.lower() {
            Err(e) => e.to_string(),
            Ok(_) => panic!("a sine law with period 0 must be refused by the lowering"),
        };
        println!("zero period: {e}");
        assert!(
            e.contains("motion.patches[1].law.period") && e.contains("SPEC-LIT 105.12"),
            "{e}"
        );

        let case = motion_case(
            r#", "motion": { "patches": [
                { "patch": "xa", "rule": "fixed" },
                { "patch": "xb", "rule": "move",
                  "law": { "kind": "linear", "velocity": [0, 0, 0] } }
            ] }"#,
        )
        .expect("the zero-velocity case should parse");
        let e = match case.lower() {
            Err(e) => e.to_string(),
            Ok(_) => panic!("a law that moves nothing must be refused by the lowering"),
        };
        println!("moves nothing: {e}");
        assert!(e.contains("moves nothing") && e.contains("fixed"), "{e}");
    }

    #[test]
    fn the_motion_reader_refuses_a_law_on_a_fixed_patch_and_a_move_without_one() {
        let e = match motion_case(
            r#", "motion": { "patches": [
                { "patch": "xa", "rule": "fixed",
                  "law": { "kind": "linear", "velocity": [1, 0, 0] } },
                { "patch": "xb", "rule": "move",
                  "law": { "kind": "linear", "velocity": [1, 0, 0] } }
            ] }"#,
        ) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("a law on a `fixed` patch must be refused on read"),
        };
        println!("law on fixed: {e}");
        assert!(e.contains("motion.patches"), "{e}");

        let e = match motion_case(
            r#", "motion": { "patches": [
                { "patch": "xa", "rule": "fixed" },
                { "patch": "xb", "rule": "move" }
            ] }"#,
        ) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("a `move` without a law must be refused on read"),
        };
        println!("move without a law: {e}");
        assert!(e.contains("motion.patches"), "{e}");
    }

    /// SPEC-LIT 141.7: a JSONC rule's `gamg` block lowers onto the same
    /// `GamgControls` the dictionary route reads; `mergeLevels` and
    /// `agglomerator` are refused by name; a block on a rule that names no
    /// GAMG is refused, because nothing would read it.
    #[test]
    fn a_jsonc_gamg_block_reaches_the_controls_and_its_refusals_name_the_key() {
        let rules = |gamg: &str, solver: &str, precon: &str| -> serde_json::Result<Vec<JsonSolverRule>> {
            serde_json::from_str(&format!(
                r#"[{{ "match": "p", "solver": "{solver}", "preconditioner": "{precon}", "tolerance": 1e-8{gamg} }}]"#
            ))
        };
        let full = r#", "gamg": { "smoother": "l1Jacobi", "nPreSweeps": 1, "nPostSweeps": 3,
            "nCellsInCoarsestLevel": 200, "maxLevels": 4, "cacheAgglomeration": false }"#;
        for (solver, precon) in [("GAMG", "diagonal"), ("PCG", "GAMG")] {
            let sc = solver_for(&rules(full, solver, precon).expect("parses"), "p").expect("lowers");
            let g = sc.gamg;
            assert_eq!(crate::io::case::gamg_smoother_name(g.cycle.hierarchy.smoother), "l1Jacobi");
            assert_eq!((g.cycle.n_pre, g.cycle.n_post), (1, 3));
            assert_eq!(g.cycle.hierarchy.n_cells_coarsest, 200);
            assert_eq!(g.cycle.hierarchy.max_levels, 4);
            assert!(!g.cache_agglomeration);
        }
        // No block: the defaults.
        let sc = solver_for(&rules("", "GAMG", "diagonal").expect("parses"), "p").expect("lowers");
        assert_eq!(sc.gamg, crate::io::case::GamgControls::default());

        for key in [r#""mergeLevels": 1"#, r#""agglomerator": "faceAreaPair""#] {
            let e = rules(&format!(r#", "gamg": {{ {key} }}"#), "GAMG", "diagonal")
                .expect_err(key)
                .to_string();
            let name = key.split('"').nth(1).expect("key name");
            assert!(e.contains(name) && e.contains("smoother"), "{key}: {e}");
        }
        let e = solver_for(&rules(full, "PBiCGStab", "DILU").expect("parses"), "p")
            .expect_err("a gamg block without GAMG")
            .to_string();
        assert!(e.contains("gamg") && e.contains("PBiCGStab") && e.contains("DILU"), "{e}");

        let _guard = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        for (block, needle) in [
            (r#", "gamg": { "smoother": "GaussSeidel" }"#, "Chebyshev"),
            (r#", "gamg": { "nPreSweeps": 0, "nPostSweeps": 0 }"#, "both 0"),
            (r#", "gamg": { "maxLevels": 0 }"#, "maxLevels"),
        ] {
            let e = solver_for(&rules(block, "GAMG", "diagonal").expect("parses"), "p")
                .expect_err(block)
                .to_string();
            assert!(e.contains(needle) && e.contains("numerics.solvers"), "{block}: {e}");
        }
    }

    /// A `fixedProfile` case text - `u` and `t` are the rule's U and T bodies.
    fn profile_case_text(u: &str, t: &str) -> String {
        format!(
            r#"{{
                "name": "fixedProfileTest",
                "mesh": {{
                    "kind": "cartesian",
                    "bounds": {{ "min": [0,0,0], "max": [1,0.1,0.1] }},
                    "cells": [4, 1, 1],
                    "boundaries": {{
                        "xmin": "xa", "xmax": "xb", "ymin": "ya",
                        "ymax": "yb", "zmin": "inlet", "zmax": "zb"
                    }}
                }},
                "physics": {{
                    "gravity": [0, 0, 0],
                    "fluid": {{ "nu": 1e-5, "Pr": 0.7, "Prt": 0.85, "TRef": 300 }},
                    "buoyancy": "densityRatio"
                }},
                "patches": [
                    {{ "match": "inlet", "kind": "inlet",
                       "U": {u}, "T": {t}, "p": {{ "type": "zeroGradient" }} }},
                    {{ "match": ".*", "kind": "wall" }}
                ],
                "initial": {{ "U": [0,0,0], "T": 300, "p": 0 }},
                "numerics": {{
                    "algorithm": {{ "kind": "PIMPLE", "correctors": 2 }},
                    "ddt": "Euler",
                    "div": {{ "default": "Gauss upwind" }},
                    "grad": "Gauss linear",
                    "laplacian": {{ "snGrad": "corrected", "nonOrthogonalCorrectors": 0 }},
                    "solvers": []
                }},
                "run": {{ "endTime": 1e-3, "deltaT": 1e-4 }}
            }}"#
        )
    }

    /// A JSONC scalar and vector `fixedProfile` lower to the same
    /// [`PatchFieldSpec`] a dictionary entry gives - type_name and the
    /// `direction`/`origin`/`profile` entries, bit for bit (SPEC-LIT §120.1).
    #[test]
    fn json_fixed_profile_matches_the_dictionary_spec() {
        let t = r#"{ "type": "fixedProfile", "direction": [0, 1, 0], "origin": 0.5,
                     "profile": [[0, 300], [0.5, 300], [0.5000001, 900], [1, 900]] }"#;
        let u = r#"{ "type": "fixedProfile", "direction": [0, 1, 0], "origin": 0.5,
                     "profile": [[0, [1, 0, 0]], [1, [2, 0, 0]]] }"#;
        let lowered = read_case_jsonc_str(&profile_case_text(u, t), "fixture")
            .and_then(|c| c.lower())
            .expect("a fixedProfile inlet lowers");

        let mut want_t = PatchFieldSpec {
            type_name: "fixedProfile".to_string(),
            ..PatchFieldSpec::default()
        };
        want_t.extra.insert("direction".into(), "(0 1 0)".into());
        want_t.extra.insert("origin".into(), "0.5".into());
        want_t
            .extra
            .insert("profile".into(), "table ((0 300) (0.5 300) (0.5000001 900) (1 900))".into());
        assert_eq!(
            lowered.t_field.as_ref().unwrap().boundary["inlet"],
            want_t,
            "the scalar profile IS the dictionary entry"
        );

        let mut want_u = PatchFieldSpec {
            type_name: "fixedProfile".to_string(),
            ..PatchFieldSpec::default()
        };
        want_u.extra.insert("direction".into(), "(0 1 0)".into());
        want_u.extra.insert("origin".into(), "0.5".into());
        want_u.extra.insert("profile".into(), "table ((0 (1 0 0)) (1 (2 0 0)))".into());
        assert_eq!(lowered.u_field.boundary["inlet"], want_u, "the vector profile too");
    }

    /// `fixedProfile`'s shape refusals come by name at lowering: one point,
    /// a decreasing `s`, a zero direction - each names "fixedProfile" and
    /// ends with its section (SPEC-LIT §120.1).
    #[test]
    fn json_fixed_profile_is_refused_by_name() {
        let u_ok = r#"{ "type": "fixedValue", "value": [0, 0, 0] }"#;
        for why in [
            r#"{ "type": "fixedProfile", "direction": [1, 0, 0], "profile": [[0, 300]] }"#,
            r#"{ "type": "fixedProfile", "direction": [1, 0, 0],
                 "profile": [[0, 300], [0.5, 900], [0.4, 600]] }"#,
            r#"{ "type": "fixedProfile", "direction": [0, 0, 0],
                 "profile": [[0, 300], [1, 900]] }"#,
        ] {
            let e = read_case_jsonc_str(&profile_case_text(u_ok, why), "fixture")
                .and_then(|c| c.lower())
                .err()
                .expect("a bad fixedProfile is refused");
            let m = format!("{e}");
            assert!(m.contains("fixedProfile"), "{why}: {m}");
            assert!(m.ends_with("(SPEC-LIT §120.1)"), "{why}: {m}");
        }

        // The vector side refuses the same way - a zero direction on U.
        let u_bad = r#"{ "type": "fixedProfile", "direction": [0, 0, 0],
                         "profile": [[0, [1, 0, 0]], [1, [2, 0, 0]]] }"#;
        let t_ok = r#"{ "type": "fixedValue", "value": 300 }"#;
        let e = read_case_jsonc_str(&profile_case_text(u_bad, t_ok), "fixture")
            .and_then(|c| c.lower())
            .err()
            .expect("a bad vector fixedProfile is refused");
        let m = format!("{e}");
        assert!(m.contains("rule \"inlet\" U") && m.contains("fixedProfile"), "{m}");
    }

    /// GPU-free, end to end: on a 4 x 1 x 2 cartesian mesh the zmin `T` step
    /// `fixedProfile` lowers and `scalar_boundary` writes 300, 300, 900, 900
    /// on the four zmin faces, bitwise. The face centres are x = 0.125,
    /// 0.375, 0.625, 0.875 - outside the 1e-7 ramp between 0.5 and
    /// 0.5000001, so even the linear table gives the step values exactly
    /// (SPEC-LIT §120.1).
    #[test]
    fn json_fixed_profile_seeds_the_t_boundary_bitwise() {
        let t = r#"{ "type": "fixedProfile", "direction": [1, 0, 0],
                     "profile": [[0, 300], [0.5, 300], [0.5000001, 900], [1, 900]] }"#;
        let lowered = read_case_jsonc_str(
            &profile_case_text(r#"{ "type": "fixedValue", "value": [0, 0, 0] }"#, t),
            "fixture",
        )
        .and_then(|c| c.lower())
        .expect("the fixedProfile case lowers");
        let m = lowered.build_host_mesh().expect("the host mesh builds");
        let raw = lowered.t_field.as_ref().unwrap().to_raw(m.n_cells);
        let b = crate::field_setup::scalar_boundary(&raw, &m, &raw.internal)
            .expect("the T boundary builds");

        let p = m.patches.iter().find(|p| p.name == "inlet").expect("the zmin patch");
        assert_eq!(p.size, 4, "the zmin patch is the 4 x 1 inlet disk");
        let want = [300.0 as Scalar, 300.0 as Scalar, 900.0 as Scalar, 900.0 as Scalar];
        for (i, w) in want.iter().enumerate() {
            assert_eq!(
                b.ref_value[p.start + i].to_bits(),
                w.to_bits(),
                "zmin face {i}"
            );
        }
    }

    /// CHR-16's Sandia Flame D case (`../cases/sandiaFlameD.jsonc`) lowers:
    /// the true wedge, kEpsilon with C1 = 1.6, 21 species with N2 inert, EDC,
    /// and the inlet's U, T and every species as `fixedProfile` or
    /// `fixedValue` as listed below (SPEC-LIT §134.8).
    #[test]
    fn sandia_flame_d_case_lowers() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../cases/sandiaFlameD.jsonc");
        let lowered = read_case_jsonc(&path)
            .and_then(|c| c.lower())
            .expect("../cases/sandiaFlameD.jsonc lowers");

        assert!(lowered.wedge.is_some(), "the case is a true wedge");
        assert_eq!(lowered.turbulence_model.as_deref(), Some("kEpsilon"));
        assert_eq!(lowered.turbulence_coeffs, vec![("C1".to_string(), 1.6)]);

        let chem = lowered.chem.as_ref().expect("the species blocks lower");
        assert_eq!(chem.species.names.len(), 21);
        assert_eq!(chem.species.inert, "N2");
        assert!(matches!(
            chem.combustion,
            crate::io::case_chem::LoweredCombustion::Edc { psr_span, .. } if psr_span == 20.0
        ));

        // The inlet's radial steps: r = 0.003725 (mid inner wall) and 0.009275
        // (mid outer wall). The numbers are the lowering's shortest `{}` text.
        let bp = [0.0, 0.003725, 0.0037251, 0.009275, 0.0092751, 0.0742];
        let steps = |jet: f64, pilot: f64, coflow: f64| -> String {
            let v = [jet, jet, pilot, pilot, coflow, coflow];
            let pts: Vec<String> =
                bp.iter().zip(v).map(|(s, y)| format!("({s} {y})")).collect();
            format!("table ({})", pts.join(" "))
        };
        let steps_v = |j: [f64; 3], p: [f64; 3], c: [f64; 3]| -> String {
            let v = [j, j, p, p, c, c];
            let pts: Vec<String> = bp
                .iter()
                .zip(v)
                .map(|(s, y)| format!("({s} ({} {} {}))", y[0], y[1], y[2]))
                .collect();
            format!("table ({})", pts.join(" "))
        };

        let inlet_u = &lowered.u_field.boundary["inlet"];
        assert_eq!(inlet_u.type_name, "fixedProfile");
        assert_eq!(inlet_u.extra["direction"], "(1 0 0)");
        assert_eq!(inlet_u.extra["origin"], "0");
        assert_eq!(
            inlet_u.extra["profile"],
            steps_v([0.0, 0.0, 49.6], [0.0, 0.0, 11.4], [0.0, 0.0, 0.9])
        );
        let inlet_t = &lowered.t_field.as_ref().unwrap().boundary["inlet"];
        assert_eq!(inlet_t.type_name, "fixedProfile");
        assert_eq!(inlet_t.extra["profile"], steps(302.0, 1880.0, 302.0));
        assert!(lowered.t_field.as_ref().unwrap().boundary["outlet"].type_name == "inletOutlet");

        // Nine species carry the three streams' values (jet | pilot | coflow)
        // as `fixedProfile`; the other eleven are 0 everywhere: `fixedValue 0`.
        let profiles: [(&str, f64, f64, f64); 9] = [
            ("CH4", 0.1563714015, 0.0, 0.0),
            ("O2", 0.1964954433, 0.0540, 0.2357443221),
            ("H2O", 0.0, 0.0942, 0.006255677917),
            ("H2", 0.0, 1.29e-4, 0.0),
            ("H", 0.0, 2.48e-5, 0.0),
            ("O", 0.0, 7.47e-4, 0.0),
            ("OH", 0.0, 0.0028, 0.0),
            ("CO", 0.0, 4.07e-3, 0.0),
            ("CO2", 0.0, 0.1098, 0.0),
        ];
        for (name, jet, pilot, coflow) in profiles {
            let f = chem
                .species
                .fields
                .iter()
                .find(|f| f.name == name)
                .unwrap_or_else(|| panic!("{name} is a solved species"));
            let b = &f.boundary["inlet"];
            assert_eq!(b.type_name, "fixedProfile", "{name}");
            assert_eq!(b.extra["profile"], steps(jet, pilot, coflow), "{name}");
        }
        for name in
            ["HO2", "CH2", "CH2(S)", "CH3", "CH2O", "HCO", "CH3O", "C2H4", "C2H5", "C2H6", "AR"]
        {
            let f = chem
                .species
                .fields
                .iter()
                .find(|f| f.name == name)
                .unwrap_or_else(|| panic!("{name} is a solved species"));
            let b = &f.boundary["inlet"];
            assert_eq!(b.type_name, "fixedValue", "{name}");
            assert_eq!(b.value, vec![0.0 as Scalar], "{name}");
        }
    }

    /// SPEC-LIT 125.8.1: `initial.regions` lowers onto
    /// [`LoweredCase::initial_regions`] in file order, and every refusal
    /// names its JSON path - the compressibleTube-style 10-cell tube, two
    /// regions, and the five ways a region can fail to state anything a gas
    /// law could carry.
    #[test]
    fn initial_regions_lower_in_order_and_refuse_by_name() {
        // The tube with (or without) `physics.compressible`, with (or
        // without) `initial.T`, and the `regions` list appended to `initial`.
        let case = |compressible: bool, initial_t: bool, regions: &str| {
            let compressible = if compressible {
                r#",
                "compressible": {
                    "gamma": 1.4, "W": 0.0289647, "Pr": 0.71,
                    "viscosity": { "model": "const", "mu": 0 },
                    "pOperating": 1e5
                }"#
            } else {
                ""
            };
            let initial_t = if initial_t { ", \"T\": 300.0" } else { "" };
            format!(
                r#"{{
                "name": "regionsTest",
                "mesh": {{
                    "kind": "cartesian",
                    "bounds": {{ "min": [0, 0, 0], "max": [1, 0.1, 0.1] }},
                    "cells": [10, 1, 1],
                    "boundaries": {{
                        "xmin": "xa", "xmax": "xb", "ymin": "ya",
                        "ymax": "yb", "zmin": "za", "zmax": "zb"
                    }}
                }},
                "physics": {{
                    "gravity": [0, 0, 0],
                    "fluid": {{ "nu": 1e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 300 }},
                    "buoyancy": "densityRatio"{compressible}
                }},
                "patches": [
                    {{ "match": "xa", "kind": "wall" }},
                    {{ "match": "xb", "kind": "wall" }},
                    {{ "match": ".*", "kind": "symmetry" }}
                ],
                "initial": {{ "U": [0, 0, 0], "p": 0.0{initial_t}{regions} }},
                "numerics": {{
                    "algorithm": {{ "kind": "PIMPLE", "correctors": 2, "outerCorrectors": 1 }},
                    "ddt": "Euler",
                    "div": {{ "default": "Gauss upwind" }},
                    "grad": "Gauss linear",
                    "laplacian": {{ "snGrad": "corrected", "nonOrthogonalCorrectors": 0 }},
                    "solvers": []
                }},
                "run": {{ "endTime": 1e-5, "deltaT": 1e-5 }}
            }}"#
            )
        };
        let lower =
            |t: String| read_case_jsonc_str(&t, "regionsTest").and_then(|c| c.lower());
        let two = r#",
                "regions": [
                    { "box": { "min": [0.5, -1, -1], "max": [1.5, 1, 1] },
                      "p": -90000, "T": 278.69221457362016 },
                    { "box": { "min": [0.25, 0, 0], "max": [0.75, 0.1, 0.1] },
                      "U": [10, 0, 0], "p": -1 }
                ]"#;
        let l = lower(case(true, true, two)).expect("the two-region case lowers");
        assert_eq!(l.initial_regions.len(), 2, "both regions lower, in order");
        assert_eq!(l.initial_regions[0].min, [0.5, -1.0, -1.0]);
        assert_eq!(l.initial_regions[0].max, [1.5, 1.0, 1.0]);
        assert_eq!(l.initial_regions[0].u, None);
        assert_eq!(l.initial_regions[0].p, Some(-90000.0));
        assert_eq!(l.initial_regions[0].t, Some(278.69221457362016));
        assert_eq!(l.initial_regions[1].min, [0.25, 0.0, 0.0]);
        assert_eq!(l.initial_regions[1].max, [0.75, 0.1, 0.1]);
        assert_eq!(l.initial_regions[1].u, Some([10.0, 0.0, 0.0]));
        assert_eq!(l.initial_regions[1].p, Some(-1.0));
        assert_eq!(l.initial_regions[1].t, None);

        // (a) no `physics.compressible`: only one driver applies regions.
        let e = lower(case(false, true, two))
            .err().expect("regions without a gas law")
            .to_string();
        assert!(
            e.contains("initial.regions") && e.contains("ofgpu-compressible") && e.contains("SPEC-LIT 125.8.1"),
            "{e}"
        );
        // (b) none of U, p or T stated.
        let e = lower(case(true, true, r#", "regions": [ { "box": { "min": [0, 0, 0], "max": [1, 1, 1] } } ]"#))
            .err().expect("a region that overrides nothing")
            .to_string();
        assert!(e.contains("initial.regions[0]"), "{e}");
        // (c) min[k] > max[k], and a non-finite bound - the same path.
        let bad = |min: &str, max: &str| {
            format!(
                r#", "regions": [ {{ "box": {{ "min": {min}, "max": {max} }}, "p": 0 }} ]"#
            )
        };
        let e = lower(case(true, true, &bad("[0.75, 0, 0]", "[0.25, 0.1, 0.1]")))
            .err().expect("min above max")
            .to_string();
        assert!(e.contains("initial.regions[0].box"), "{e}");
        let mut c = read_case_jsonc_str(&case(true, true, two), "regionsTest").expect("parses");
        c.initial.regions[0].bounds.max[0] = f64::INFINITY;
        let e = c
            .lower()
            .err().expect("a non-finite bound")
            .to_string();
        assert!(e.contains("initial.regions[0].box"), "{e}");
        // (d) T stated while `initial.T` is absent - reachable on a
        // non-compressible case only, so the per-region checks run before
        // the driver gate.
        let e = lower(case(false, false, r#", "regions": [ { "box": { "min": [0, 0, 0], "max": [1, 1, 1] }, "T": 300 } ]"#))
            .err().expect("a region T without initial.T")
            .to_string();
        assert!(e.contains("initial.regions[0].T"), "{e}");
        // (e) a stated T <= 0.
        let e = lower(case(true, true, r#", "regions": [ { "box": { "min": [0, 0, 0], "max": [1, 1, 1] }, "T": 0 } ]"#))
            .err().expect("a region at zero temperature")
            .to_string();
        assert!(e.contains("initial.regions[0].T"), "{e}");
    }

    /// SPEC-LIT 159.12: `initial.regions` lowers beside a `dust.cloud` -
    /// the hot kernel `ofgpu-lowmach` lights a Phase B cloud with - while
    /// the same regions without the cloud are still refused, the message
    /// now naming the cloud exception.
    #[test]
    fn initial_regions_lower_beside_a_cloud() {
        // The 4x1x1 box, non-compressible, all-wall: the species,
        // chemistry and combustion blocks exactly as
        // `lowmach_cloud::tests::box_case` states them, `dust` either the
        // cloud block or gone, `regions` inside `initial`.
        let cloud = r#""concentration": 0.012, "diameter": 1e-5, "parcelsPerCell": 2,
    "composition": { "moisture": 0.05, "volatile": 0.75, "char": 0.15, "ash": 0.05 },
    "rhoP": 1500, "cpP": 1500, "emissivity": 0.9,
    "devolatilisation": { "A": 1.5e5, "Ea": 7.4e4, "dH": 1e5 },
    "char": { "C0": 5e-12, "A": 2e-3, "Ea": 7.9e4, "hs": 0.3 }"#;
        let regions = r#",
                "regions": [ { "box": { "min": [-1, -1, -1], "max": [0.0015, 1, 1] }, "T": 2000 } ]"#;
        let case = |dust: &str| {
            format!(
                r#"{{
  "name": "cloudKernel",
  "mesh": {{
    "kind": "cartesian",
    "bounds": {{ "min": [0, 0, 0], "max": [0.004, 0.001, 0.001] }},
    "cells": [4, 1, 1],
    "boundaries": {{ "xmin": "wallX0", "xmax": "wallX1", "ymin": "wallY0",
      "ymax": "wallY1", "zmin": "wallZ0", "zmax": "wallZ1" }}
  }},
  "physics": {{
    "gravity": [0, 0, 0],
    "fluid": {{ "nu": 1.5e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }},
    "buoyancy": "densityRatio"
  }},
  "patches": [
    {{
      "match": ".*", "kind": "wall",
      "U": {{ "type": "fixedValue", "value": [0, 0, 0] }},
      "p": {{ "type": "zeroGradient" }},
      "T": {{ "type": "zeroGradient" }}
    }}
  ],
  "initial": {{ "U": [0, 0, 0], "T": 300, "p": 0.0{regions} }},
  "species": {{
    "names": ["VOL", "O2", "H2O", "CO2", "N2"], "inert": "N2",
    "initial": {{ "VOL": 0.0, "O2": 0.233, "H2O": 0.0, "CO2": 0.0 }}, "patches": []
  }},
  "chemistry": {{ "mechanism": "volatile1.ck", "thermo": "tm4513_thermo.dat" }},
  "combustion": {{ "model": "laminar" }},
{dust}
  "numerics": {{
    "algorithm": {{ "kind": "PIMPLE", "correctors": 2 }},
    "ddt": "Euler",
    "div": {{ "default": "Gauss upwind", "div(phi,U)": "Gauss upwind", "div(phi,T)": "bounded Gauss upwind" }},
    "grad": "Gauss linear",
    "laplacian": {{ "snGrad": "corrected", "nonOrthogonalCorrectors": 0 }},
    "relaxation": {{ "U": 1.0, "p": 1.0, "T": 1.0, "Yi": 1.0 }},
    "solvers": [
      {{ "match": "p", "solver": "PCG", "preconditioner": "DIC", "tolerance": 1e-13, "relTol": 0.0, "maxIter": 2000 }},
      {{ "match": "U", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-13, "relTol": 0.0, "maxIter": 2000 }},
      {{ "match": "T", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-14, "relTol": 0.0, "maxIter": 2000 }},
      {{ "match": "Yi", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-14, "relTol": 0.0, "maxIter": 2000 }}
    ]
  }},
  "run": {{ "endTime": 2e-4, "deltaT": 1e-5 }}
}}"#,
                regions = regions,
                dust = dust,
            )
        };
        let with = |dust: &str| {
            read_case_jsonc_str(&case(dust), "cloudKernel").and_then(|c| c.lower())
        };
        let dust = format!(r#"  "dust": {{ "cloud": {{ {cloud} }} }},"#, cloud = cloud);
        let l = with(&dust).expect("the kernel lowers beside the cloud");
        assert_eq!(l.initial_regions.len(), 1, "the kernel lowers");
        assert_eq!(l.initial_regions[0].min, [-1.0, -1.0, -1.0]);
        assert_eq!(l.initial_regions[0].max, [0.0015, 1.0, 1.0]);
        assert_eq!(l.initial_regions[0].t, Some(2000.0));
        assert_eq!(l.initial_regions[0].u, None);
        assert_eq!(l.initial_regions[0].p, None);
        assert!(l.cloud.is_some(), "the cloud lowers beside the kernel");
        // The same text without the `dust` key: the regions are still the
        // compressible driver's alone, and the refusal names the exception.
        let e = with("")
            .err()
            .expect("regions without the cloud stay refused")
            .to_string();
        assert!(
            e.contains("initial.regions")
                && e.contains("ofgpu-compressible")
                && e.contains("SPEC-LIT 159.12"),
            "{e}"
        );
    }

    /// SPEC-LIT 125.8.1: [`LoweredCase::apply_initial_regions`] selects by
    /// ABSOLUTE cell centre, closed on both ends, a later region overriding
    /// an earlier one where the boxes overlap, and refuses a box that
    /// selects no cell.
    #[test]
    fn initial_regions_apply_by_cell_centre() {
        let case = r#"{
            "name": "applyTest",
            "mesh": {
                "kind": "cartesian",
                "bounds": { "min": [0, 0, 0], "max": [1, 0.01, 0.01] },
                "cells": [10, 1, 1],
                "boundaries": {
                    "xmin": "endA", "xmax": "endB", "ymin": "sideA",
                    "ymax": "sideB", "zmin": "sideC", "zmax": "sideD"
                }
            },
            "physics": {
                "gravity": [0, 0, 0],
                "fluid": { "nu": 1e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 300 },
                "buoyancy": "densityRatio",
                "compressible": {
                    "gamma": 1.4, "W": 0.0289647, "Pr": 0.71,
                    "viscosity": { "model": "const", "mu": 0 },
                    "pOperating": 1e5
                }
            },
            "patches": [
                { "match": "endA", "kind": "wall" },
                { "match": "endB", "kind": "wall" },
                { "match": "(sideA|sideB|sideC|sideD)", "kind": "symmetry" }
            ],
            "initial": { "U": [0, 0, 0], "p": 0.0, "T": 300.0 },
            "numerics": {
                "algorithm": { "kind": "PIMPLE", "correctors": 2, "outerCorrectors": 1 },
                "ddt": "Euler",
                "div": { "default": "Gauss upwind" },
                "grad": "Gauss linear",
                "laplacian": { "snGrad": "corrected", "nonOrthogonalCorrectors": 0 },
                "solvers": []
            },
            "run": { "endTime": 1e-5, "deltaT": 1e-5 }
        }"#;
        let lower = || {
            read_case_jsonc_str(case, "applyTest")
                .and_then(|c| c.lower())
                .expect("the apply case lowers")
        };
        let hm = lower().build_host_mesh().expect("the tube meshes");
        assert_eq!(hm.n_cells, 10);

        // The two overlapping regions, in order.
        let mut l = lower();
        l.initial_regions = vec![
            LoweredInitialRegion {
                min: [0.5, -1.0, -1.0],
                max: [1.5, 1.0, 1.0],
                u: None,
                p: Some(-90000.0),
                t: Some(278.69221457362016),
                alpha: None,
            },
            LoweredInitialRegion {
                min: [0.75, -1.0, -1.0],
                max: [1.5, 1.0, 1.0],
                u: Some([1.0, 0.0, 0.0]),
                p: Some(-1.0),
                t: None,
                alpha: None,
            },
        ];
        let mut u = l.u_field.to_raw(hm.n_cells);
        let mut p = l.p_field.to_raw(hm.n_cells);
        let mut t = l.t_field.as_ref().expect("initial.T").to_raw(hm.n_cells);
        let counts = l
            .apply_initial_regions(&hm, &mut u, &mut p, &mut t)
            .expect("both regions select cells");
        assert_eq!(counts, vec![5, 3], "x >= 0.5 is five cells, x >= 0.75 three");
        // Cells 0..4 keep the uniform values.
        for c in 0..5 {
            assert_eq!(p.internal[c], 0.0 as Scalar, "cell {c} keeps the uniform p");
            assert_eq!(t.internal[c], 300.0 as Scalar, "cell {c} keeps the uniform T");
            assert_eq!(u.internal[c], Vec3::ZERO, "cell {c} keeps the uniform U");
        }
        // Cells 5 and 6 carry region 1 only; cells 7..9, region 2's override
        // of p and U - and region 1's T, which region 2 does not state.
        for c in 5..7 {
            assert_eq!(p.internal[c], -90000.0 as Scalar, "cell {c} takes region 1's p");
            assert_eq!(t.internal[c], 278.69221457362016 as Scalar, "cell {c} takes region 1's T");
            assert_eq!(u.internal[c], Vec3::ZERO, "cell {c} keeps the uniform U");
        }
        for c in 7..10 {
            assert_eq!(p.internal[c], -1.0 as Scalar, "cell {c} takes region 2's p");
            assert_eq!(t.internal[c], 278.69221457362016 as Scalar, "cell {c} keeps region 1's T");
            assert_eq!(u.internal[c].x, 1.0 as Scalar, "cell {c} takes region 2's U");
        }

        // A box off the mesh is refused by name.
        l.initial_regions
            .push(LoweredInitialRegion { min: [2.0; 3], max: [3.0; 3], u: None, p: Some(-1.0), t: None, alpha: None });
        let e = l
            .apply_initial_regions(&hm, &mut u, &mut p, &mut t)
            .expect_err("the off-mesh box")
            .to_string();
        assert!(e.contains("initial.regions[2]") && e.contains("selects no cell"), "{e}");

        // No regions: nothing is touched, and nothing is asked.
        l.initial_regions.clear();
        let counts = l
            .apply_initial_regions(&hm, &mut u, &mut p, &mut t)
            .expect("no regions at all");
        assert!(counts.is_empty(), "no region, no count");
    }

    /// SPEC-LIT §158.8: a minimal case's `vent` block lowers onto the
    /// [`crate::dust::vent::VentSpec`] (`wall` defaulting to `noSlip`), and
    /// [`LoweredCase::refuse_vent`] names the one driver that runs it.
    #[test]
    fn the_vent_block_lowers_and_is_refused_beside_a_sector() {
        let mut case = minimal_case_with_mesh("");
        case.vent = Some(crate::dust::vent::JsonVent {
            normal: [1.0, 0.0, 0.0],
            p_stat: 1.0e4,
            centre: Some([0.5, 0.5, 0.5]),
            radius: Some(0.2),
            faces: None,
            wall: None,
            probes: None,
        });
        let low = case.lower().expect("a vent case on a box lowers");
        let v = low.vent.as_ref().expect("the block lowers onto a spec");
        assert_eq!(v.p_stat, 1.0e4);
        assert_eq!(v.wall, crate::dust::vent::MembraneWall::NoSlip);
        let e = low.refuse_vent().err().expect("the vent is refused");
        assert!(e.to_string().contains("ofgpu-compressible"), "{e}");
    }

    // ------------------------------------------------------------------
    //  T20-TRB-02a: nuTilda, gamma and ReThetat (SPEC-LIT 58.1, 89.1, 91.1)
    // ------------------------------------------------------------------

    /// The brief's fixtures: `"SA"` is FX-SA (SpalartAllmaras, lowRe, nu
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
            "LM" | "GM" => {
                // Every ReThetat entry sits on its own line, so FX-GM is
                // FX-LM with those lines dropped.
                let strip = |s: &str| -> String {
                    s.lines()
                        .filter(|l| model == "LM" || !l.contains("\"ReThetat\""))
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                (
                    "5e-6",
                    if model == "LM" {
                        r#""model": "kOmegaSSTLM", "wallFunctions": { "kappa": 0.41, "E": 9.8 }, "wallTreatment": "standard""#
                    } else {
                        r#""model": "kOmegaSSTGamma", "wallFunctions": { "kappa": 0.41, "E": 9.8 }, "wallTreatment": "standard""#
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

    fn trb02_lower(text: &str) -> Result<LoweredCase> {
        read_case_jsonc_str(text, "trb02 fixture")?.lower()
    }

    /// T-A1: `initial.nuTilda` lowers onto `nu_tilda_field` with its stated
    /// patch conditions, the wall rule that states none takes `fixedValue 0`
    /// (SPEC-LIT 56.7), and `wallTreatment lowRe` is accepted under SA.
    #[test]
    fn jsonc_nu_tilda_lowers_with_the_sa_wall_row() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let l = trb02_lower(&trb02_case_text("SA")).expect("FX-SA lowers");
        let f = l.nu_tilda_field.as_ref().expect("initial.nuTilda lowers");
        assert_eq!(f.internal_uniform, 3e-5 as Scalar);
        assert_eq!(f.dimensions, "[0 2 -1 0 0 0 0]");
        let b = |p: &str| f.boundary.get(p).unwrap_or_else(|| panic!("no {p}")).clone();
        assert_eq!(b("inlet").type_name, "fixedValue");
        assert_eq!(b("inlet").value, vec![3e-5 as Scalar]);
        assert_eq!(b("plate").type_name, "fixedValue");
        assert_eq!(b("plate").value, vec![0.0 as Scalar]);
        assert_eq!(b("top").type_name, "zeroGradient");
        assert_eq!(b("outlet").type_name, "zeroGradient");
        assert_eq!(b("back").type_name, "empty");
        assert_eq!(b("front").type_name, "empty");
        let nut = l.nut_field.as_ref().expect("initial.nut lowers");
        assert_eq!(nut.boundary["plate"].type_name, "nutLowReWallFunction");
        assert!(l.gamma_field.is_none() && l.re_thetat_field.is_none());
        assert_eq!(l.turbulence_field("nuTilda"), Some(f));
        assert!(l.turbulence_field("bogus").is_none());
        assert!(l.turbulence_field("gamma").is_none());
    }

    /// T-A2: `initial.gamma` and `initial.ReThetat` lower dimensionless, the
    /// wall rule that states neither takes `zeroGradient` for both
    /// (Langtry & Menter 2009).
    #[test]
    fn jsonc_gamma_and_rethetat_lower_with_the_transition_wall_row() {
        let l = trb02_lower(&trb02_case_text("LM")).expect("FX-LM lowers");
        let g = l.gamma_field.as_ref().expect("initial.gamma lowers");
        assert_eq!(g.internal_uniform, 1.0 as Scalar);
        assert_eq!(g.dimensions, "[0 0 0 0 0 0 0]");
        assert_eq!(g.boundary["inlet"].type_name, "fixedValue");
        assert_eq!(g.boundary["inlet"].value, vec![1.0 as Scalar]);
        assert_eq!(g.boundary["plate"].type_name, "zeroGradient");
        let r = l.re_thetat_field.as_ref().expect("initial.ReThetat lowers");
        assert_eq!(r.internal_uniform, 108.41486914151307 as Scalar);
        assert_eq!(r.dimensions, "[0 0 0 0 0 0 0]");
        assert_eq!(r.boundary["inlet"].type_name, "fixedValue");
        assert_eq!(r.boundary["inlet"].value, vec![108.41486914151307 as Scalar]);
        assert_eq!(r.boundary["plate"].type_name, "zeroGradient");
        assert!(l.nu_tilda_field.is_none());
        assert_eq!(l.turbulence_field("ReThetat"), Some(r));
        // FX-GM states no ReThetat at all.
        let gm = trb02_lower(&trb02_case_text("GM")).expect("FX-GM lowers");
        assert!(gm.gamma_field.is_some() && gm.re_thetat_field.is_none());
    }

    /// T-A3: the three keys follow the constraint refusal (R2) and the
    /// non-wall condition rule (R1) of the four that came before them.
    #[test]
    fn jsonc_new_turbulence_keys_follow_the_constraint_and_condition_rules() {
        let sa = trb02_case_text("SA").replace(
            r#"{ "match": "(back|front)", "kind": "empty" }"#,
            r#"{ "match": "(back|front)", "kind": "empty", "nuTilda": { "type": "zeroGradient" } }"#,
        );
        let e = trb02_lower(&sa).err().expect("nuTilda on an empty rule is refused").to_string();
        assert!(e.contains("CONSTRAINT") && e.contains("\"nuTilda\""), "{e}");

        let lm = trb02_case_text("LM")
            .replace(r#""ReThetat": { "type": "fixedValue", "value": 108.41486914151307 },"#, "");
        let e = trb02_lower(&lm).err().expect("the inlet without ReThetat is refused").to_string();
        assert!(e.contains("has no \"ReThetat\" condition"), "{e}");
        assert!(e.contains("initial.ReThetat is given"), "{e}");
    }

    /// L-J5 (T20-VOF-09, SPEC-LIT 20.12): the two-phase keys are in the
    /// schema, all optional - no definition's `required` list moved.
    #[test]
    fn the_vof_keys_are_in_the_schema_and_no_required_list_moved() {
        let s: serde_json::Value = serde_json::from_str(&emit_schema()).expect("the schema is JSON");
        let defs = s.get("$defs").or_else(|| s.get("definitions")).expect("definitions");
        for d in ["JsonVof", "JsonVofPhase", "JsonVofAlpha", "JsonMarangoni", "JsonPhaseChange"] {
            assert!(defs.get(d).is_some(), "no definition {d}");
        }
        assert!(s["properties"].get("vof").is_some(), "no vof at the root");
        for (d, p) in [
            ("JsonPatchRule", "alpha"),
            ("JsonInitial", "alpha"),
            ("JsonInitialRegion", "alpha"),
            ("JsonRun", "maxDeltaT"),
        ] {
            assert!(defs[d]["properties"].get(p).is_some(), "{d} has no {p}");
        }
        // The lists of the schema shipped before the two-phase keys.
        for (d, required) in [
            ("", &["name", "mesh", "physics", "patches", "initial", "numerics", "run"][..]),
            ("JsonPhysics", &["gravity", "fluid", "buoyancy"]),
            ("JsonFluid", &["nu", "Pr", "Prt", "TRef"]),
            ("JsonPatchRule", &["match", "kind"]),
            ("JsonInitial", &["U", "p"]),
            ("JsonInitialRegion", &["box"]),
            ("JsonRun", &["endTime", "deltaT"]),
            ("JsonNumerics", &["algorithm", "ddt", "div", "grad", "laplacian", "solvers"]),
            ("JsonAlgorithm", &["kind"]),
            ("JsonSolverRule", &["match", "solver", "preconditioner", "tolerance"]),
        ] {
            let of = if d.is_empty() { &s["required"] } else { &defs[d]["required"] };
            assert_eq!(*of, serde_json::json!(required), "{d}: its required list moved");
        }
    }
}
