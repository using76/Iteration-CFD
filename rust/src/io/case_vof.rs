// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The JSONC route of `ofgpu-vof` (T20-VOF-09, SPEC-LIT §20.12): the `vof`
//! case block, and the constructors that build from a lowered JSONC case the
//! SAME values the dictionary readers of `crate::vof` build from a case
//! directory.
//!
//! [`lower_for_vof`] is the driver's entry: [`refuse_for_vof`] judges the case
//! as it was STATED (a key no equation of the run reads is refused by its
//! JSONC path), then [`JsonCase::lower`] lowers it, [`JsonVof::lower`] doing
//! the `vof` block. [`vof_properties`], [`vof_controls`], [`vof_thermal`],
//! [`vof_ras`], [`vof_phase_change`] and [`vof_fields`] are the twins of
//! `VofProperties::from_case`, `VofControls::from_case`,
//! `VofThermal::from_case`, `VofRas::from_case`,
//! `PhaseChangeModel::from_case` and the `0/` reads, and [`vof_motion`] of
//! `TankMotionSpec::from_case` (§20.14). Every number is one
//! `as Scalar` of the parsed f64, and a derived one is computed in `Scalar`
//! in the dictionary reader's order, so the same decimal text gives the same
//! `Scalar` on both routes and in both builds.
//!
//! The keys take the dictionary's spellings. A setting the dictionary route
//! refuses through `unsupported_note` goes through it here too, so
//! `-permissive` downgrades both alike.
//!
//! Written from:
//!   ofgpu SPEC-LIT.md §20.12 - the key table, the refusals, the defaults
//!   ofgpu SPEC-LIT.md §20.1-§20.11 - what each key means
//!   docs/05-io-redesign.md §4.1 - the JSONC format, one lowering
//!
//! Provenance: ORIGINAL. No external source. No GPL-licensed source was
//! consulted.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::io::case::{LinearSolverKind, Preconditioner, SolverControls};
use crate::io::case_json::{
    resolve_patch_rule, AlgorithmKind, BuoyancyModel, JsonCase, JsonPatchRule, JsonPhysics, LoweredCase,
    PatchPresetKind, TurbulenceKind, WallTreatmentKind,
};
use crate::io::contract::unsupported_note;
use crate::io::fields::{RawScalarField, RawVectorField};
use crate::io::polymesh::PolyMeshRaw;
use crate::io::regex::Regex;
use crate::marangoni::MarangoniModel;
use crate::tank_motion::{JsonTankMotion, TankMotionSpec};
use crate::gas_law::GasSpace;
use crate::vof_fluid::Named;
use crate::vof_gas_space::{close, expansion, StatedGas};
use crate::vof_interface_gravity::InterfaceGravity;
use crate::vof_interface_heat::Kinetics;
use crate::vof_interface_layer::{Renewal, Strain, SurfaceLayer};
use crate::mesh::HostMesh;
use crate::timescheme::DdtScheme;
use crate::vof::{PhaseChangeModel, VofControls, VofProperties, VofRas, VofThermal, VOF_RAS_MODELS};
use crate::vof_thinc::{ThincControls, ALPHA_DIV_MENU, THINC_NOTE};
use crate::{Label, Scalar, Vec3};

/// The section every refusal of this route names.
const SEC: &str = "SPEC-LIT 20.12";

fn config(key: &str, why: impl std::fmt::Display) -> Error {
    Error::Config(format!("{key}: {why} ({SEC})"))
}

// ==========================================================================
//  The `vof` block
// ==========================================================================

/// The `vof` block (SPEC-LIT 20.12): the two phases of an `ofgpu-vof` case,
/// the surface tension and the settings of the alpha step. `ofgpu-vof` runs
/// it; every other driver refuses the case by name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = named_or_stated)]
pub struct JsonVof {
    /// A liquid and its vapour by their name (SPEC-LIT 20.20): the case gets
    /// their numbers at saturation at `pressure` wherever it states none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fluid: Option<String>,
    /// The tank's absolute pressure, Pa; with `fluid`, and then required.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressure: Option<f64>,
    /// The numbers of `fluid` and where each came from, for the start of the
    /// run to print; the reader's, not a key.
    #[serde(skip)]
    pub named: Option<Named>,
    /// Exactly two; the first is phase 1, the one `alpha` counts.
    pub phases: Vec<JsonVofPhase>,
    /// Surface tension, N/m (SPEC-LIT 20.4); 0 for none.
    pub sigma: f64,
    /// The alpha step's settings (SPEC-LIT 20.1, 20.2); every entry optional.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<JsonVofAlpha>,
    /// Where gravity's face force takes g . x: `mixture` (default), at the
    /// face, or `sharp`, on the interface (SPEC-LIT 20.15).
    #[serde(rename = "interfaceGravity", default, skip_serializing_if = "Option::is_none")]
    pub interface_gravity: Option<String>,
    /// Thermal Marangoni (SPEC-LIT 20.7, 87); needs `initial.T`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub marangoni: Option<JsonMarangoni>,
    /// Mass transfer between the phases (SPEC-LIT 20.8, 20.9, 20.16); phase 1 is
    /// the liquid.
    #[serde(rename = "phaseChange", default, skip_serializing_if = "Option::is_none")]
    pub phase_change: Option<JsonPhaseChange>,
    /// The tank is closed: the vapour stays in it, and its pressure follows
    /// from its mass and its heat (SPEC-LIT 20.21). With `phaseChange` model
    /// `InterfaceHeat`, whose `layer` is then `age`, and walls all round.
    #[serde(rename = "gasSpace", default, skip_serializing_if = "Option::is_none")]
    pub gas_space: Option<JsonGasSpace>,
    /// Warm fluid weighs less, the liquid by `phases[0].beta`, the gas by one
    /// over its temperature (SPEC-LIT 20.21); needs `phaseChange` model
    /// `InterfaceHeat`. Default false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub buoyancy: Option<bool>,
    /// The tank's motion (SPEC-LIT 20.14); absent, the tank stands still.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motion: Option<JsonTankMotion>,
}

/// One phase of the `vof` block: exactly one of `mu` and `nu`; `cp` and
/// `kappa` with `initial.T` only, and then required.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = phase_by_name)]
pub struct JsonVofPhase {
    /// Phase 1's name also names the fraction field, `alpha.<name>`.
    pub name: String,
    /// Density, kg/m3.
    pub rho: f64,
    /// Dynamic viscosity, Pa s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mu: Option<f64>,
    /// Kinematic viscosity, m2/s; `mu = rho nu` with this phase's `rho`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nu: Option<f64>,
    /// Specific heat, J/(kg K).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cp: Option<f64>,
    /// Thermal conductivity, W/(m K).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kappa: Option<f64>,
    /// Thermal expansion of phase 1, 1/K, with `buoyancy` alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beta: Option<f64>,
}

/// `vof.gasSpace`: the gas of a closed tank (SPEC-LIT 20.21).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonGasSpace {
    /// Pa, absolute, at the start; required without `vof.fluid`, whose
    /// `vof.pressure` states it otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressure: Option<f64>,
    /// Absent, the tank is sealed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vent: Option<JsonGasVent>,
}

/// `vof.gasSpace.vent`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonGasVent {
    /// The pressure the vent does not let the gas pass, Pa, absolute.
    #[serde(rename = "setPressure")]
    pub set_pressure: f64,
    /// `hold`, the default: gas leaves as fast as that takes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
}

/// `vof.alpha`: the alpha step's settings, by their dictionary spellings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonVofAlpha {
    /// Interface compression (SPEC-LIT 20.1); default 1.
    #[serde(rename = "cAlpha", default, skip_serializing_if = "Option::is_none")]
    pub c_alpha: Option<f64>,
    /// A prescribed sub-cycle count, 1 to `maxAlphaSubCycles`; absent, the
    /// count follows from `maxAlphaCo` (SPEC-LIT 20.2).
    #[serde(rename = "nAlphaSubCycles", default, skip_serializing_if = "Option::is_none")]
    pub n_alpha_sub_cycles: Option<Label>,
    /// Zalesak limiter iterations (SPEC-LIT 20.2); default 3.
    #[serde(rename = "nAlphaLimiterIters", default, skip_serializing_if = "Option::is_none")]
    pub n_alpha_limiter_iters: Option<Label>,
    /// The Courant number of one sub-cycle, in (0, 1]; default 0.5.
    #[serde(rename = "maxAlphaCo", default, skip_serializing_if = "Option::is_none")]
    pub max_alpha_co: Option<f64>,
    /// The sub-cycle ceiling, at least 1; default 100.
    #[serde(rename = "maxAlphaSubCycles", default, skip_serializing_if = "Option::is_none")]
    pub max_alpha_sub_cycles: Option<Label>,
}

/// `vof.marangoni`: a surface tension linear in the transported `T`
/// (SPEC-LIT 87.2). `vof.sigma` is the tension at `T0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonMarangoni {
    /// d sigma / dT, N/(m K); 0 leaves the model off.
    #[serde(rename = "dSigmaDT")]
    pub d_sigma_dt: f64,
    /// The temperature `vof.sigma` is stated at, K.
    #[serde(rename = "T0")]
    pub t0: f64,
    /// The floor under sigma, N/m; default 0.
    #[serde(rename = "sigmaMin", default, skip_serializing_if = "Option::is_none")]
    pub sigma_min: Option<f64>,
}

/// `vof.phaseChange`: one mass-transfer model with its coefficients, by
/// their dictionary spellings. Kunz, Merkle and SchnerrSauer are the
/// cavitation models of SPEC-LIT 20.8 (no `initial.T`); Lee is SPEC-LIT
/// 20.9's thermal model and InterfaceHeat 20.16's (both need `initial.T`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "model", deny_unknown_fields)]
#[schemars(transform = change_by_name)]
pub enum JsonPhaseChange {
    Kunz {
        /// Saturation pressure, Pa, in the level of `p`.
        #[serde(rename = "pSat")]
        p_sat: f64,
        #[serde(rename = "UInf")]
        u_inf: f64,
        #[serde(rename = "tInf")]
        t_inf: f64,
        #[serde(rename = "Cc")]
        c_c: f64,
        #[serde(rename = "Cv")]
        c_v: f64,
    },
    Merkle {
        /// Saturation pressure, Pa, in the level of `p`.
        #[serde(rename = "pSat")]
        p_sat: f64,
        #[serde(rename = "UInf")]
        u_inf: f64,
        #[serde(rename = "tInf")]
        t_inf: f64,
        #[serde(rename = "Cc")]
        c_c: f64,
        #[serde(rename = "Cv")]
        c_v: f64,
    },
    SchnerrSauer {
        /// Saturation pressure, Pa, in the level of `p`.
        #[serde(rename = "pSat")]
        p_sat: f64,
        /// Bubbles per m3 of liquid.
        n: f64,
        /// Default 1.
        #[serde(rename = "Cc", default, skip_serializing_if = "Option::is_none")]
        c_c: Option<f64>,
        /// Default 1.
        #[serde(rename = "Cv", default, skip_serializing_if = "Option::is_none")]
        c_v: Option<f64>,
    },
    Lee {
        /// Saturation temperature, K.
        #[serde(rename = "TSat")]
        t_sat: f64,
        /// J/kg.
        #[serde(rename = "latentHeat")]
        latent_heat: f64,
        /// 1/s.
        #[serde(rename = "rEvap")]
        r_evap: f64,
        /// 1/s.
        #[serde(rename = "rCond")]
        r_cond: f64,
    },
    /// The heat conducted to the interface over the latent heat.
    InterfaceHeat {
        /// Saturation temperature, K.
        #[serde(rename = "TSat")]
        t_sat: f64,
        /// J/kg.
        #[serde(rename = "latentHeat")]
        latent_heat: f64,
        /// `none` (the default: the interface at `TSat`), `Tanasawa` or
        /// `Schrage`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        kinetics: Option<String>,
        /// Accommodation coefficient, above 0 and at most 1; with `Tanasawa`
        /// and `Schrage`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sigma: Option<f64>,
        /// kg/mol; with `Tanasawa` and `Schrage`.
        #[serde(rename = "molarMass", default, skip_serializing_if = "Option::is_none")]
        molar_mass: Option<f64>,
        /// The vapour's pressure, Pa, whose saturation temperature is `TSat`;
        /// with `Schrage`.
        #[serde(rename = "pRef", default, skip_serializing_if = "Option::is_none")]
        p_ref: Option<f64>,
        /// How the surface's thermal layer is found: `none` (the default) by
        /// the cells, `age` by its law, on cells of any size (SPEC-LIT 20.17).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        layer: Option<String>,
        /// s, at least 0 (the default): the layer's age at a first start; with
        /// `layer` `age`.
        #[serde(rename = "initialAge", default, skip_serializing_if = "Option::is_none")]
        initial_age: Option<f64>,
        /// With `layer` `age`: `resolved` strains the layer by the velocity on
        /// the cells; `none` (the default) leaves that out, since a wave gives
        /// back what it strains.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        strain: Option<String>,
        /// With `layer` `age`: `breaking` (the default) renews a surface that
        /// breaks, from the energy the liquid loses; `none` does not. Without
        /// gravity, a viscosity of the liquid, or beside a turbulence closure
        /// it is `none` (SPEC-LIT 20.17).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        renewal: Option<String>,
    },
}

// ==========================================================================
//  The schema of a named fluid (SPEC-LIT 20.20)
// ==========================================================================

/// Take `keys` out of a definition's `required` list.
fn no_longer_required(of: &mut serde_json::Map<String, serde_json::Value>, keys: &[&str]) {
    if let Some(list) = of.get_mut("required").and_then(|r| r.as_array_mut()) {
        list.retain(|k| !keys.iter().any(|x| k == x));
        if list.is_empty() {
            of.remove("required");
        }
    }
}

fn phase_by_name(s: &mut schemars::Schema) {
    no_longer_required(s.ensure_object(), &["name", "rho"]);
}

fn change_by_name(s: &mut schemars::Schema) {
    for model in s.get_mut("oneOf").and_then(|o| o.as_array_mut()).into_iter().flatten() {
        if let Some(model) = model.as_object_mut() {
            no_longer_required(model, &["TSat", "latentHeat"]);
        }
    }
}

/// What a name gives is required without one, and a name needs its pressure.
fn named_or_stated(s: &mut schemars::Schema) {
    use serde_json::json;
    let s = s.ensure_object();
    no_longer_required(s, &["phases", "sigma"]);
    let names = crate::saturation::FLUIDS.map(|f| f.name());
    for (key, kind) in [("fluid", "string"), ("pressure", "number")] {
        s["properties"][key]["type"] = json!(kind);
    }
    s["properties"]["fluid"]["enum"] = json!(names);
    s.insert("dependentRequired".into(), json!({ "fluid": ["pressure"], "pressure": ["fluid"] }));
    s.insert("if".into(), json!({ "not": { "required": ["fluid"] } }));
    let thermal = json!({
        "if": { "type": "object", "properties": { "model": { "enum": ["Lee", "InterfaceHeat"] } }, "required": ["model"] },
        "then": { "required": ["TSat", "latentHeat"] }
    });
    s.insert(
        "then".into(),
        json!({
            "required": ["phases", "sigma"],
            "properties": { "phases": { "items": { "required": ["name", "rho"] } }, "phaseChange": thermal }
        }),
    );
}

// ==========================================================================
//  Lowering
// ==========================================================================

/// The `vof` block, lowered: plain data, every number already a `Scalar`.
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredVof {
    /// The fluid the case names, if it names one; its numbers are in the
    /// fields below like any others.
    pub fluid: Option<Named>,
    /// Phase 1, phase 2.
    pub names: [String; 2],
    /// The mixture, `g` from `physics.gravity`.
    pub props: VofProperties,
    /// `physics.fluid.Prt`, read with `initial.T` only.
    pub prt: Scalar,
    /// Each phase's `(cp, kappa)`; `None` without `initial.T`.
    pub cp_kappa: Option<[(Scalar, Scalar); 2]>,
    /// `vof.alpha`'s entries that [`VofControls`] holds (`cAlpha` is in
    /// [`Self::props`]).
    pub n_alpha_sub_cycles: Option<Label>,
    pub n_alpha_limiter_iters: Option<Label>,
    pub max_alpha_co: Option<Scalar>,
    pub max_alpha_sub_cycles: Option<Label>,
    /// SPEC-LIT 20.15, for [`VofControls`] too.
    pub interface_gravity: InterfaceGravity,
    /// `Some` only for a non-zero `dSigmaDT`.
    pub marangoni: Option<MarangoniModel>,
    pub phase_change: Option<PhaseChangeModel>,
    /// SPEC-LIT 20.21: the closed tank, and the liquid's expansion, 1/K.
    pub gas_space: Option<GasSpace>,
    pub beta: Option<f64>,
    /// SPEC-LIT 20.14: the tank's motion, its table not yet read.
    pub motion: Option<TankMotionSpec>,
    /// SPEC-LIT 20.13: the THINC spelling of `numerics.div`'s alpha entry,
    /// which [`lower_for_vof`] reads - the block does not hold it.
    pub thinc: Option<ThincControls>,
}

impl JsonVof {
    /// Lower the block against the case's `physics` and `initial.T`. Every
    /// refusal names its JSONC path.
    pub fn lower(&self, physics: &JsonPhysics, initial_t: Option<f64>) -> Result<LoweredVof> {
        let [p1, p2] = self.phases.as_slice() else {
            return Err(config(
                "vof.phases",
                format!("names {} phase(s); ofgpu-vof is a two-phase solver and needs exactly two", self.phases.len()),
            ));
        };
        for (i, p) in self.phases.iter().enumerate() {
            if p.name.is_empty() || p.name.contains(|c: char| c.is_whitespace() || c == '/' || c == '\\') {
                return Err(config(
                    &format!("vof.phases[{i}].name"),
                    format!(
                        "\"{}\" must be one word without a slash; phase 1's name is part of the file name \
                         alpha.<name>",
                        p.name
                    ),
                ));
            }
        }
        if p1.name == p2.name {
            return Err(config("vof.phases[1].name", format!("\"{}\" is phase 1's name too", p2.name)));
        }
        let (rho1, mu1) = phase_transport(0, p1)?;
        let (rho2, mu2) = phase_transport(1, p2)?;

        let sigma = self.sigma as Scalar;
        if !(sigma.is_finite() && sigma >= 0.0) {
            return Err(config("vof.sigma", format!("{}; a surface tension is not negative", self.sigma)));
        }
        let alpha = self.alpha.as_ref();
        let mut props = VofProperties { rho1, rho2, mu1, mu2, sigma, ..VofProperties::default() };
        props.g = Vec3::new(
            physics.gravity[0] as Scalar,
            physics.gravity[1] as Scalar,
            physics.gravity[2] as Scalar,
        );
        if let Some(v) = alpha.and_then(|a| a.c_alpha) {
            props.c_alpha = v as Scalar;
            if !(props.c_alpha.is_finite() && props.c_alpha >= 0.0) {
                return Err(config("vof.alpha.cAlpha", format!("{v}; it is defined on [0, inf)")));
            }
        }

        let cp_kappa = match initial_t {
            Some(_) => Some([phase_thermal(0, p1)?, phase_thermal(1, p2)?]),
            None => {
                refuse_stray_thermal(&self.phases)?;
                None
            }
        };
        let mut phase_change =
            self.phase_change.as_ref().map(|p| p.lower(&self.phases, &props, self.gas_space.is_some())).transpose()?;
        let gas_space = self.lower_gas_space(&props, cp_kappa, &mut phase_change)?;
        let beta = self.lower_buoyancy(phase_change.as_ref())?;
        Ok(LoweredVof {
            fluid: self.named.clone(),
            names: [p1.name.clone(), p2.name.clone()],
            props,
            prt: physics.fluid.prt as Scalar,
            cp_kappa,
            n_alpha_sub_cycles: alpha.and_then(|a| a.n_alpha_sub_cycles),
            n_alpha_limiter_iters: alpha.and_then(|a| a.n_alpha_limiter_iters),
            max_alpha_co: alpha.and_then(|a| a.max_alpha_co).map(|v| v as Scalar),
            max_alpha_sub_cycles: alpha.and_then(|a| a.max_alpha_sub_cycles),
            interface_gravity: match &self.interface_gravity {
                Some(raw) => InterfaceGravity::parse("vof.interfaceGravity", raw)?,
                None => InterfaceGravity::Mixture,
            },
            marangoni: self.marangoni.as_ref().map(|m| m.lower(sigma, initial_t)).transpose()?.flatten(),
            phase_change,
            gas_space,
            beta,
            motion: self.motion.as_ref().map(|m| m.lower("vof.motion")).transpose()?,
            thinc: None,
        })
    }
}

impl JsonVof {
    /// `gasSpace`; the saturation `change` starts at is then the tables'.
    fn lower_gas_space(
        &self,
        props: &VofProperties,
        cp_kappa: Option<[(Scalar, Scalar); 2]>,
        change: &mut Option<PhaseChangeModel>,
    ) -> Result<Option<GasSpace>> {
        let Some(g) = &self.gas_space else { return Ok(None) };
        let stated = StatedGas {
            pressure: g.pressure,
            vent: g.vent.as_ref().map(|v| (Some(v.set_pressure), v.mode.clone())),
        };
        let cp = cp_kappa.map_or(0.0, |c| f64::from(c[1].0));
        close("vof.gasSpace", "vof.phaseChange", &stated, self.named.as_ref(), props, cp, change).map(Some)
    }

    /// The liquid's expansion, for a case with `buoyancy`.
    fn lower_buoyancy(&self, change: Option<&PhaseChangeModel>) -> Result<Option<f64>> {
        let on = self.buoyancy == Some(true);
        if let Some((i, p)) = self.phases.iter().enumerate().find(|(i, p)| p.beta.is_some() && !(on && *i == 0)) {
            let why = if i == 0 { "read with vof.buoyancy: true alone" } else { "the gas expands by 1/T; leave it out" };
            return Err(config(&format!("vof.phases[{i}].beta"), format!("{}: {why} (SPEC-LIT 20.21)", p.beta.unwrap_or(0.0))));
        }
        on.then(|| expansion("vof.phases[0].beta", self.phases[0].beta, change)).transpose()
    }
}

/// `(rho, mu)` of phase `i`, `mu = rho nu` formed in `Scalar`.
fn phase_transport(i: usize, p: &JsonVofPhase) -> Result<(Scalar, Scalar)> {
    let rho = p.rho as Scalar;
    if !(rho.is_finite() && rho > 0.0) {
        return Err(config(&format!("vof.phases[{i}].rho"), format!("{} is not a positive density", p.rho)));
    }
    let (key, stated, mu) = match (p.mu, p.nu) {
        (Some(mu), None) => ("mu", mu, mu as Scalar),
        (None, Some(nu)) => ("nu", nu, rho * nu as Scalar),
        (Some(_), Some(_)) => {
            return Err(config(
                &format!("vof.phases[{i}]"),
                format!("phase {} states both mu (dynamic) and nu (kinematic); state one of them", p.name),
            ))
        }
        (None, None) => {
            return Err(config(
                &format!("vof.phases[{i}]"),
                format!("phase {} states neither mu (dynamic) nor nu (kinematic); state one of them", p.name),
            ))
        }
    };
    if !(mu.is_finite() && mu >= 0.0) {
        return Err(config(&format!("vof.phases[{i}].{key}"), format!("{stated} is not a viscosity")));
    }
    Ok((rho, mu))
}

/// `(cp, kappa)` of phase `i` in a case with `initial.T`, both required.
fn phase_thermal(i: usize, p: &JsonVofPhase) -> Result<(Scalar, Scalar)> {
    let positive = |key: &str, v: Option<f64>| -> Result<Scalar> {
        let key = format!("vof.phases[{i}].{key}");
        let Some(v) = v else {
            return Err(config(
                &key,
                "missing; initial.T is given, so the energy equation of SPEC-LIT 20.7 is on, and it needs each \
                 phase's cp (J/(kg K)) and kappa (W/(m K))",
            ));
        };
        let s = v as Scalar;
        if !(s.is_finite() && s > 0.0) {
            return Err(config(&key, format!("{v} is not a finite positive number")));
        }
        Ok(s)
    };
    Ok((positive("cp", p.cp)?, positive("kappa", p.kappa)?))
}

/// A phase's `cp` or `kappa` in a case without `initial.T`, refused as
/// `VofThermal::from_case` refuses the dictionary's stray one.
fn refuse_stray_thermal(phases: &[JsonVofPhase]) -> Result<()> {
    for (i, p) in phases.iter().enumerate() {
        for (key, v) in [("cp", p.cp), ("kappa", p.kappa)] {
            if let Some(v) = v {
                return unsupported_note(
                    &format!("vof.phases[{i}].{key}"),
                    &v.to_string(),
                    &[],
                    &format!(
                        "{key} is read only by the two-phase energy equation of SPEC-LIT 20.7, which runs when \
                         the case states initial.T; this case states none ({SEC})"
                    ),
                    "nothing - the run stays isothermal",
                    (),
                );
            }
        }
    }
    Ok(())
}

impl JsonMarangoni {
    fn lower(&self, sigma: Scalar, initial_t: Option<f64>) -> Result<Option<MarangoniModel>> {
        if initial_t.is_none() {
            return unsupported_note(
                "vof.marangoni.dSigmaDT",
                &self.d_sigma_dt.to_string(),
                &[],
                &format!(
                    "a surface tension linear in T needs the energy equation of SPEC-LIT 20.7: state initial.T and \
                     each phase's cp and kappa ({SEC})"
                ),
                "no Marangoni model",
                None,
            );
        }
        if self.d_sigma_dt == 0.0 {
            return Ok(None);
        }
        let m = MarangoniModel {
            sigma0: sigma,
            dsigma_dt: self.d_sigma_dt as Scalar,
            t0: self.t0 as Scalar,
            sigma_min: self.sigma_min.map(|v| v as Scalar).unwrap_or(0.0),
        };
        m.validate().map_err(|e| config("vof.marangoni", e))?;
        Ok(Some(m))
    }
}

impl JsonPhaseChange {
    /// `closed`: with `gasSpace`, whose surface has a layer by its age.
    fn lower(&self, phases: &[JsonVofPhase], props: &VofProperties, closed: bool) -> Result<PhaseChangeModel> {
        let s = |v: f64| v as Scalar;
        let model = match *self {
            Self::Kunz { p_sat, u_inf, t_inf, c_c, c_v } => PhaseChangeModel::Kunz {
                p_sat: s(p_sat),
                u_inf: s(u_inf),
                t_inf: s(t_inf),
                c_c: s(c_c),
                c_v: s(c_v),
            },
            Self::Merkle { p_sat, u_inf, t_inf, c_c, c_v } => PhaseChangeModel::Merkle {
                p_sat: s(p_sat),
                u_inf: s(u_inf),
                t_inf: s(t_inf),
                c_c: s(c_c),
                c_v: s(c_v),
            },
            Self::SchnerrSauer { p_sat, n, c_c, c_v } => PhaseChangeModel::SchnerrSauer {
                p_sat: s(p_sat),
                n: s(n),
                c_c: s(c_c.unwrap_or(1.0)),
                c_v: s(c_v.unwrap_or(1.0)),
            },
            Self::Lee { t_sat, latent_heat, r_evap, r_cond } => PhaseChangeModel::Lee {
                t_sat: s(t_sat),
                latent_heat: s(latent_heat),
                r_evap: s(r_evap),
                r_cond: s(r_cond),
            },
            Self::InterfaceHeat { t_sat, latent_heat, ref kinetics, sigma, molar_mass, p_ref, ref layer, initial_age, ref strain, ref renewal } => {
                PhaseChangeModel::InterfaceHeat {
                    t_sat: s(t_sat),
                    latent_heat: s(latent_heat),
                    kinetics: lower_kinetics(kinetics.as_deref(), [sigma, molar_mass, p_ref])?,
                    layer: lower_layer(layer.as_deref().or(closed.then_some("age")), initial_age, [strain.as_deref(), renewal.as_deref()])?,
                }
            }
        };
        let key = format!("vof.phaseChange (model {})", model.name());
        if props.rho1 < props.rho2 {
            return Err(config(
                &key,
                format!(
                    "phase 1 ({}, rho {}) is the liquid and phase 2 ({}, rho {}) its vapour, so rho1 >= rho2 is \
                     required; list the liquid first in vof.phases",
                    phases[0].name, props.rho1, phases[1].name, props.rho2
                ),
            ));
        }
        model.validate().map_err(|e| config(&key, e))?;
        Ok(model)
    }
}

// ==========================================================================
//  What the route refuses (SPEC-LIT 20.12)
// ==========================================================================

/// The driver's entry: [`refuse_for_vof`], then the one lowering. The blocks
/// other drivers run are refused by the first; `LoweredCase`'s own refusers
/// stay as the backstop.
pub fn lower_for_vof(json: &JsonCase) -> Result<LoweredCase> {
    let mut c = refuse_for_vof(json)?;
    let alpha = Equations::of(&c).alpha;
    let thinc = stated_thinc(&c, alpha.trim_start_matches("alpha."))?;
    if thinc.is_some() {
        // THINC is the alpha step's scheme and none of the convection schemes
        // the shared lowering parses.
        for key in alpha_div_keys("phi", &alpha).iter().chain(&alpha_div_keys("phirb", &alpha)) {
            c.numerics.div.remove(key);
        }
    }
    let mut l = c.lower()?;
    if let Some(v) = &mut l.vof {
        v.thinc = thinc;
    }
    l.refuse_parcels()?;
    l.refuse_chemistry()?;
    l.refuse_radiation()?;
    l.refuse_dust()?;
    l.refuse_vent()?;
    l.refuse_compressible()?;
    Ok(l)
}

/// The start of a phase-change run names the walls whose rule states no `T`
/// (SPEC-LIT 20.16): the lowering makes them `thermalWallFunction`, which in a
/// laminar run is a wall held at the temperature it starts with.
pub fn walls_without_t(json: &JsonCase, lowered: &LoweredCase) -> Result<Option<String>> {
    let Some(t) = lowered.t_field.as_ref().filter(|_| json.vof.as_ref().is_some_and(|v| v.phase_change.is_some())) else {
        return Ok(None);
    };
    let mut walls = Vec::new();
    for (name, spec) in &t.boundary {
        if spec.type_name == "thermalWallFunction" && resolve_patch_rule(&json.patches, name)?.t.is_none() {
            walls.push(name.as_str());
        }
    }
    Ok((!walls.is_empty()).then(|| {
        format!(
            "walls whose rule in patches states no \"T\": {}. Each is held at the temperature it starts with, and heat \
             flows in or out through it; an insulated wall needs \"T\": {{ \"type\": \"zeroGradient\" }} (SPEC-LIT 20.16)",
            walls.join(", ")
        )
    }))
}

/// Refuse by its JSONC path what an `ofgpu-vof` run cannot honour, and give
/// back the case to lower: the stated one, or, under `-permissive`, the one
/// with the substitutions its warnings named (a laminar run for a turbulence
/// model outside the three, `Euler` for another `numerics.ddt`).
///
/// It reads the case as stated rather than lowered: the lowering fills the
/// defaults in, and a default filled in cannot be told from a key stated.
pub fn refuse_for_vof(json: &JsonCase) -> Result<JsonCase> {
    let mut c = json.clone();
    let Some(vof) = &json.vof else {
        return Err(Error::Config(format!(
            "vof: this JSONC case states no vof block, and ofgpu-vof needs two phases ({SEC}). A single-phase JSONC \
             case runs with ofgpu-lowmach"
        )));
    };
    refuse_blocks(json)?;
    refuse_physics(json)?;
    if !turbulence_runs(json)? {
        run_laminar(&mut c)?;
    }
    let run = Equations::of(&c);
    refuse_fields(&c, &run)?;
    refuse_patches(&c, &run)?;

    let alg = &json.numerics.algorithm;
    if alg.kind == AlgorithmKind::Simple {
        return Err(config(
            "numerics.algorithm.kind",
            "SIMPLE is a steady algorithm and ofgpu-vof marches in time; write \"PISO\" or \"PIMPLE\", which mean \
             the same step here",
        ));
    }
    if alg.correctors == Some(0) {
        return Err(config("numerics.algorithm.correctors", "0; the step needs at least one pressure corrector"));
    }
    if let Some(n) = alg.outer_correctors {
        if !(1..=1024).contains(&n) {
            return Err(config(
                "numerics.algorithm.outerCorrectors",
                format!("{n}; the outer loop takes 1 to 1024 passes per step (SPEC-LIT 20.11)"),
            ));
        }
    }
    let ddt = DdtScheme::parse(&json.numerics.ddt).ok();
    if !matches!(ddt, Some(DdtScheme::Euler | DdtScheme::Backward)) {
        unsupported_note(
            "numerics.ddt",
            json.numerics.ddt.trim(),
            &["Euler", "backward"],
            &format!("the two time derivatives SPEC-LIT 20.11 assembles; alpha is explicit under both ({SEC})"),
            "Euler",
            (),
        )?;
        c.numerics.ddt = "Euler".to_string();
    }
    refuse_div(&c, &run)?;
    refuse_relaxation(&c, &run)?;
    refuse_solver_rules(&c, &run)?;

    let r = &json.run;
    for (key, v) in [("run.endTime", r.end_time), ("run.deltaT", r.delta_t)] {
        if !(v.is_finite() && v > 0.0) {
            return Err(config(key, format!("{v}; a two-phase run is transient and needs it above zero")));
        }
    }
    if let Some(pc) = &vof.phase_change {
        refuse_beside_phase_change(pc, &run, ddt)?;
    }
    Ok(c)
}

/// `-permissive`'s substitution for a turbulence block this driver does not
/// run: the case without the block, its fields and its numerics, as the
/// dictionary route leaves the same entries unread.
fn run_laminar(c: &mut JsonCase) -> Result<()> {
    c.turbulence = None;
    (c.initial.k, c.initial.epsilon, c.initial.omega, c.initial.nut) = (None, None, None, None);
    let energy = c.initial.t.is_some();
    for r in &mut c.patches {
        (r.k, r.epsilon, r.omega, r.nut, r.ks, r.cs) = (None, None, None, None, None, None);
        if !energy {
            r.wall_treatment = None;
        }
    }
    let closure = ["k", "epsilon", "omega"];
    c.numerics.div.retain(|k, _| !closure.iter().any(|f| *k == format!("div(phi,{f})")));
    c.numerics.relaxation.retain(|k, _| !closure.contains(&k.as_str()));
    let mut kept = Vec::new();
    for rule in std::mem::take(&mut c.numerics.solvers) {
        let re = Regex::new(&rule.pattern).map_err(Error::Config)?;
        let of = |names: &[&str]| names.iter().any(|n| re.is_match(n));
        if of(&["p_rgh", "U", "T"]) || !of(&closure) {
            kept.push(rule);
        }
    }
    c.numerics.solvers = kept;
    Ok(())
}

/// The equations a stated case has: `p_rgh` and `U`, `T` with `initial.T`,
/// `k` and the model's dissipation field under RAS.
struct Equations {
    energy: bool,
    /// The dissipation field of the RAS model.
    ras: Option<&'static str>,
    /// `alpha.<phase1>`.
    alpha: String,
}

impl Equations {
    fn of(c: &JsonCase) -> Self {
        let phase1 = c.vof.as_ref().and_then(|v| v.phases.first()).map(|p| p.name.as_str()).unwrap_or("");
        Self {
            energy: c.initial.t.is_some(),
            ras: c.turbulence.as_ref().map(|t| if t.model.contains("Omega") { "omega" } else { "epsilon" }),
            alpha: format!("alpha.{phase1}"),
        }
    }

    fn names(&self) -> Vec<&'static str> {
        let mut v = vec!["p_rgh", "U"];
        if self.energy {
            v.push("T");
        }
        if let Some(d) = self.ras {
            v.extend(["k", d]);
        }
        v
    }
}

/// The blocks other drivers run, and `output`. `motion` is the drivers'
/// shared refusal (`common::refuse_motion_block`).
fn refuse_blocks(json: &JsonCase) -> Result<()> {
    // SPEC-LIT 166.1: probes, forces and average are read; what writes whole
    // fields and checkpoints is the command line's.
    if json.output.as_ref().is_some_and(|o| o.writes_fields()) {
        return Err(config(
            "output",
            "ofgpu-vof writes through its command line; use -output, -writeInterval and -restartWrite",
        ));
    }
    for (key, stated, runs) in [
        ("sources", !json.sources.is_empty(), "ofgpu-lowmach"),
        ("parcels", json.parcels.is_some(), "ofgpu-lowmach"),
        ("species", json.species.is_some(), "ofgpu-lowmach"),
        ("chemistry", json.chemistry.is_some(), "ofgpu-lowmach"),
        ("combustion", json.combustion.is_some(), "ofgpu-lowmach"),
        ("radiation", json.radiation.is_some(), "ofgpu-lowmach"),
        ("dust", json.dust.is_some(), "ofgpu-lowmach"),
        ("vent", json.vent.is_some(), "ofgpu-compressible"),
        ("physics.compressible", json.physics.compressible.is_some(), "ofgpu-compressible"),
    ] {
        if stated {
            return Err(config(key, format!("ofgpu-vof does not read this block and would ignore it; {runs} runs it")));
        }
    }
    Ok(())
}

fn refuse_physics(json: &JsonCase) -> Result<()> {
    if json.physics.buoyancy == BuoyancyModel::Boussinesq {
        return Err(Error::Config(
            "physics.buoyancy: boussinesq is not the two-phase body force - p_rgh carries rho(alpha) g.x in full \
             (SPEC-LIT 20.5, 20.12). Write \"densityRatio\""
                .to_string(),
        ));
    }
    let f = &json.physics.fluid;
    for (key, stated, why) in [
        (
            "physics.fluid.PrtModel",
            f.prt_model.is_some(),
            "the two-phase energy equation takes the constant turbulent Prandtl number Prt (SPEC-LIT 20.7)",
        ),
        (
            "physics.fluid.rheology",
            f.rheology.is_some(),
            "each phase of vof.phases is Newtonian, with its own mu or nu; there is no per-phase rheology \
             (SPEC-LIT 20.3)",
        ),
        (
            "physics.fluid.beta",
            f.beta.is_some(),
            "the body force is rho(alpha) g, and no thermal expansion is read (SPEC-LIT 20.5)",
        ),
    ] {
        if stated {
            return Err(config(key, why));
        }
    }
    Ok(())
}

/// Whether the stated `turbulence` runs (or none is stated): `false` only
/// under `-permissive`, which runs an unsupported one laminar as the
/// dictionary route does.
fn turbulence_runs(json: &JsonCase) -> Result<bool> {
    let Some(t) = &json.turbulence else { return Ok(true) };
    let note = format!(
        "ofgpu-vof runs three RAS closures in the two-phase mixture, kEpsilon, realizableKE and kOmegaSST (SPEC-LIT \
         20.6); a case without a turbulence block is laminar ({SEC})"
    );
    let laminar = "laminar (the mixture viscosity alone)";
    if t.kind != TurbulenceKind::Ras {
        return unsupported_note("turbulence.kind", "LES", &["RAS"], &note, laminar, false);
    }
    if !VOF_RAS_MODELS.contains(&t.model.as_str()) {
        let menu = ["kEpsilon", "realizableKE", "kOmegaSST"];
        return unsupported_note("turbulence.model", &t.model, &menu, &note, laminar, false);
    }
    Ok(true)
}

/// Why a closure field stated for this run would reach no equation, or
/// `None` when the run reads it.
fn unread_closure_field(name: &str, run: &Equations) -> Option<String> {
    match (name, run.ras) {
        ("nuTilda" | "gamma" | "ReThetat", _) => {
            Some("none of ofgpu-vof's closures (kEpsilon, realizableKE, kOmegaSST) transports it".to_string())
        }
        (_, None) => Some("the case states no turbulence block, so no closure reads it".to_string()),
        ("epsilon" | "omega", Some(d)) if name != d => {
            Some(format!("the stated turbulence.model transports {d}, not {name}"))
        }
        _ => None,
    }
}

/// `initial`'s fields: `alpha` and the closure's required, the rest refused.
fn refuse_fields(c: &JsonCase, run: &Equations) -> Result<()> {
    let i = &c.initial;
    for (name, stated) in [
        ("k", i.k.is_some()),
        ("epsilon", i.epsilon.is_some()),
        ("omega", i.omega.is_some()),
        ("nut", i.nut.is_some()),
        ("nuTilda", i.nu_tilda.is_some()),
        ("gamma", i.gamma.is_some()),
        ("ReThetat", i.re_thetat.is_some()),
    ] {
        match (stated, unread_closure_field(name, run)) {
            (true, Some(why)) => return Err(config(&format!("initial.{name}"), why)),
            (false, None) => {
                return Err(config(
                    &format!("initial.{name}"),
                    "missing; a turbulent ofgpu-vof run needs k, the model's dissipation field and nut at the start \
                     (SPEC-LIT 20.6)",
                ))
            }
            _ => {}
        }
    }
    Ok(())
}

fn refuse_patches(c: &JsonCase, run: &Equations) -> Result<()> {
    let case_treatment = c.turbulence.as_ref().map(|t| t.wall_treatment).unwrap_or_default();
    for rule in &c.patches {
        let key = |f: &str| patch_key(rule, f);
        if matches!(rule.kind, PatchPresetKind::Farfield | PatchPresetKind::SupersonicInlet) {
            return Err(config(
                &key("kind"),
                "a compressible preset; an ofgpu-vof patch is a wall, an inlet, an open boundary or a constraint",
            ));
        }
        if rule.freestream.is_some() {
            return Err(config(&key("freestream"), "the state of a compressible preset, which ofgpu-vof does not have"));
        }
        if rule.turbulence.is_some() {
            return Err(config(
                &key("turbulence"),
                "no equation of an ofgpu-vof run reads an intensity and mixing length; state the patch's k, its \
                 epsilon or omega, and its nut",
            ));
        }
        if rule.t.is_some() && !run.energy {
            return Err(config(&key("T"), "the case states no initial.T, so no energy equation reads it"));
        }
        for (name, stated) in [
            ("k", rule.k.is_some()),
            ("epsilon", rule.epsilon.is_some()),
            ("omega", rule.omega.is_some()),
            ("nut", rule.nut.is_some()),
            ("nuTilda", rule.nu_tilda.is_some()),
            ("gamma", rule.gamma.is_some()),
            ("ReThetat", rule.re_thetat.is_some()),
        ] {
            if let (true, Some(why)) = (stated, unread_closure_field(name, run)) {
                return Err(config(&key(name), why));
            }
        }
        let wall = rule.kind == PatchPresetKind::Wall;
        if rule.wall_treatment.is_some() && !(wall && (run.ras.is_some() || run.energy)) {
            return Err(config(
                &key("treatment"),
                "a wall treatment fills in the closure fields and T of a wall; this rule has none of them",
            ));
        }
        let rough = rule.wall_treatment.unwrap_or(case_treatment) == WallTreatmentKind::Rough;
        for (f, stated) in [("Ks", rule.ks.is_some()), ("Cs", rule.cs.is_some())] {
            if stated && !(wall && rough && run.ras.is_some()) {
                return Err(config(&key(f), "read only by nut on a wall whose treatment is \"rough\" (SPEC-LIT 15.3)"));
            }
        }
    }
    Ok(())
}

fn patch_key(rule: &JsonPatchRule, field: &str) -> String {
    format!("patches[\"{}\"].{field}", rule.pattern)
}

/// The key of a scheme pair this case states: the first of `keys`, with
/// `default` when it states neither - the dictionary reader's order.
fn first_stated(c: &JsonCase, keys: &[String]) -> Option<String> {
    keys.iter().find(|k| c.numerics.div.contains_key(*k)).cloned()
}

/// The two spellings of the alpha flux `t`'s `numerics.div` key.
fn alpha_div_keys(t: &str, alpha: &str) -> Vec<String> {
    vec![format!("div({t},{alpha})"), format!("div({t},alpha)")]
}

/// The THINC scheme this case names for its alpha flux (SPEC-LIT 20.13).
fn stated_thinc(c: &JsonCase, phase1: &str) -> Result<Option<ThincControls>> {
    let Some(key) = first_stated(c, &alpha_div_keys("phi", &format!("alpha.{phase1}"))) else { return Ok(None) };
    ThincControls::parse_entry(&c.numerics.div[&key], &format!("numerics.div.{key}")).transpose()
}

/// `numerics.div`: the entries this run reads, and the refusal of any other.
/// An alpha entry is judged here (SPEC-LIT 20.2's `Gauss linear`, or SPEC-LIT
/// 20.13's THINC on the phi one, beside which neither spelling of the
/// compression reaches anything); a `default` is not, because the format
/// requires one and it cannot say `none`.
fn refuse_div(c: &JsonCase, run: &Equations) -> Result<()> {
    let s = |k: &str| k.to_string();
    let alpha = &run.alpha;
    let mut pairs = vec![
        vec![s("div(rhoPhi,U)"), s("div(phi,U)")],
        alpha_div_keys("phi", alpha),
        alpha_div_keys("phirb", alpha),
    ];
    if run.energy {
        pairs.push(vec![s("div(rhoPhi,T)"), s("div(phi,T)")]);
    }
    if let Some(d) = run.ras {
        pairs.push(vec![s("div(phi,k)")]);
        pairs.push(vec![format!("div(phi,{d})")]);
    }
    let read: Vec<Option<String>> = pairs.iter().map(|p| first_stated(c, p)).collect();
    for key in c.numerics.div.keys() {
        if key != "default" && !read.iter().flatten().any(|r| r == key) {
            // A pair with one spelling stated is read by that one.
            let menu: Vec<String> =
                pairs.iter().zip(&read).map(|(p, r)| r.clone().unwrap_or_else(|| p.join(" or "))).collect();
            return Err(config(
                &format!("numerics.div.{key}"),
                format!("no equation of this ofgpu-vof run reads it; it reads {}", menu.join(", ")),
            ));
        }
    }
    if stated_thinc(c, alpha.trim_start_matches("alpha."))?.is_some() {
        if let Some(key) = &read[2] {
            unsupported_note(&format!("numerics.div.{key}"), c.numerics.div[key].trim(), &[], THINC_NOTE, "ignored", ())?;
        }
        if let Some(v) = c.vof.as_ref().and_then(|v| v.alpha.as_ref()).and_then(|a| a.c_alpha) {
            unsupported_note("vof.alpha.cAlpha", &v.to_string(), &[], THINC_NOTE, "ignored", ())?;
        }
        return Ok(());
    }
    let menus: [&[&str]; 2] = [&ALPHA_DIV_MENU, &["Gauss linear"]];
    for (key, menu) in read[1..3].iter().zip(menus) {
        let Some(key) = key else { continue };
        let raw = c.numerics.div[key].trim();
        if raw.split_whitespace().collect::<Vec<_>>() != ["Gauss", "linear"] {
            unsupported_note(
                &format!("numerics.div.{key}"),
                raw,
                menu,
                &format!(
                    "the alpha step is the FCT of SPEC-LIT 20.2: a linear high-order face value plus cAlpha \
                     compression, limited by Zalesak's limiter. Compression is set by vof.alpha.cAlpha, not by the \
                     scheme ({SEC})"
                ),
                "Gauss linear (SPEC-LIT 20.2's FCT)",
                (),
            )?;
        }
    }
    Ok(())
}

fn refuse_relaxation(c: &JsonCase, run: &Equations) -> Result<()> {
    for (key, v) in &c.numerics.relaxation {
        let path = format!("numerics.relaxation.{key}");
        if key == "p_rgh" {
            unsupported_note(
                &path,
                &v.to_string(),
                &[],
                &format!(
                    "ofgpu-vof applies the p_rgh correction whole in every PISO corrector, also inside its outer loop \
                     (SPEC-LIT 20.11): there is no under-relaxation of p_rgh to set. numerics.relaxation.U is the one \
                     relaxation this loop has ({SEC})"
                ),
                "no pressure relaxation - the correction is applied whole",
                (),
            )?;
        } else if !run.names().contains(&key.as_str()) {
            let menu: Vec<&str> = run.names().into_iter().filter(|n| *n != "p_rgh").collect();
            return Err(config(
                &path,
                format!("no equation of this ofgpu-vof run reads it; it relaxes {}", menu.join(", ")),
            ));
        } else if !(*v > 0.0 && *v <= 1.0) {
            return Err(config(&path, format!("{v}; a relaxation factor is in (0, 1]")));
        }
    }
    Ok(())
}

/// Every `numerics.solvers` rule must govern an equation of the run, first
/// match winning.
fn refuse_solver_rules(c: &JsonCase, run: &Equations) -> Result<()> {
    let mut left = run.names();
    for rule in &c.numerics.solvers {
        let re = Regex::new(&rule.pattern).map_err(Error::Config)?;
        let n = left.len();
        left.retain(|e| !re.is_match(e));
        if left.len() == n {
            return Err(config(
                &format!("numerics.solvers[\"{}\"]", rule.pattern),
                format!(
                    "the rule governs no equation of this ofgpu-vof run; it solves {}, each by the first rule that \
                     matches its whole name",
                    run.names().join(", ")
                ),
            ));
        }
    }
    Ok(())
}

/// `vof.phaseChange.kinetics` with its `sigma`, `molarMass` and `pRef`: each
/// required by the kinetics that read it and refused beside the others.
fn lower_kinetics(name: Option<&str>, given: [Option<f64>; 3]) -> Result<Kinetics> {
    let keys = ["sigma", "molarMass", "pRef"];
    let need = |i: usize| -> Result<Scalar> {
        given[i].map(|v| v as Scalar).ok_or_else(|| {
            let of = name.unwrap_or("none");
            config(&format!("vof.phaseChange.{}", keys[i]), format!("missing; kinetics {of} needs it (SPEC-LIT 20.16)"))
        })
    };
    let kinetics = match name.unwrap_or("none").trim() {
        "none" => Kinetics::Equilibrium,
        "Tanasawa" => Kinetics::Tanasawa { sigma: need(0)?, molar_mass: need(1)? },
        "Schrage" => Kinetics::Schrage { sigma: need(0)?, molar_mass: need(1)?, p_ref: need(2)? },
        other => {
            return crate::io::contract::unsupported(
                "vof.phaseChange.kinetics",
                other,
                &Kinetics::MENU,
                "none - the interface at TSat (SPEC-LIT 20.12)",
                Kinetics::Equilibrium,
            )
        }
    };
    if let Some(key) = kinetics.unread().iter().find(|k| keys.iter().zip(given).any(|(n, v)| n == *k && v.is_some())) {
        return Err(config(
            &format!("vof.phaseChange.{key}"),
            format!("kinetics {} does not read it (SPEC-LIT 20.16)", kinetics.name()),
        ));
    }
    Ok(kinetics)
}

/// `vof.phaseChange.layer` with its `initialAge`, `strain` and `renewal`, which
/// `none` refuses.
fn lower_layer(name: Option<&str>, initial: Option<f64>, [strain, renewal]: [Option<&str>; 2]) -> Result<SurfaceLayer> {
    use crate::io::contract::unsupported;
    let by_cells = match name.unwrap_or("none").trim() {
        "none" => true,
        "age" => false,
        other => unsupported(
            "vof.phaseChange.layer",
            other,
            &SurfaceLayer::MENU,
            "none - the surface's thermal layer by the cells (SPEC-LIT 20.12)",
            true,
        )?,
    };
    if by_cells {
        let stated = [("initialAge", initial.is_some()), ("strain", strain.is_some()), ("renewal", renewal.is_some())];
        if let Some((key, _)) = stated.iter().find(|(_, is)| *is) {
            return Err(config(&format!("vof.phaseChange.{key}"), "layer none does not read it (SPEC-LIT 20.17)"));
        }
        return Ok(SurfaceLayer::Resolved);
    }
    let strain = match strain.map(str::trim) {
        None => Strain::default(),
        Some(w) => match Strain::named(w) {
            Some(s) => s,
            None => unsupported("vof.phaseChange.strain", w, &Strain::MENU, "none (SPEC-LIT 20.12, 20.17)", Strain::default())?,
        },
    };
    let renewal = match renewal.map(str::trim) {
        None => None,
        Some(w) => match Renewal::named(w) {
            Some(r) => Some(r),
            None => unsupported("vof.phaseChange.renewal", w, &Renewal::MENU, "the default (SPEC-LIT 20.12, 20.17)", None)?,
        },
    };
    Ok(SurfaceLayer::Age { initial: initial.unwrap_or(0.0) as Scalar, strain, renewal })
}

/// What a mass-transfer model cannot run beside (SPEC-LIT 20.8, 20.9,
/// 20.11, 20.16).
fn refuse_beside_phase_change(pc: &JsonPhaseChange, run: &Equations, ddt: Option<DdtScheme>) -> Result<()> {
    let name = match pc {
        JsonPhaseChange::Kunz { .. } => "Kunz",
        JsonPhaseChange::Merkle { .. } => "Merkle",
        JsonPhaseChange::SchnerrSauer { .. } => "SchnerrSauer",
        JsonPhaseChange::Lee { .. } => "Lee",
        JsonPhaseChange::InterfaceHeat { .. } => "InterfaceHeat",
    };
    let thermal = matches!(name, "Lee" | "InterfaceHeat");
    let key = format!("vof.phaseChange (model {name})");
    if ddt == Some(DdtScheme::Backward) {
        return Err(config(
            &key,
            "with numerics.ddt backward: the BDF2 mass flux of SPEC-LIT 20.11 carries no source term; use Euler",
        ));
    }
    if thermal && !run.energy {
        let sec = if name == "Lee" { "20.9" } else { "20.16" };
        return Err(config(
            &key,
            format!("needs the energy equation, and the case states no initial.T (SPEC-LIT {sec})"),
        ));
    }
    if !thermal && run.energy {
        return Err(config(
            &key,
            "with initial.T: the cavitation models of SPEC-LIT 20.8 carry no latent heat, and the energy equation \
             of SPEC-LIT 20.7 would read the mass exchange as sensible heat; run without initial.T",
        ));
    }
    Ok(())
}

// ==========================================================================
//  The constructors: what `ofgpu-vof` builds from a case directory, built
//  from the lowered JSONC case
// ==========================================================================

/// The lowered `vof` block; [`lower_for_vof`] refused a case without one.
fn block(l: &LoweredCase) -> Result<&LoweredVof> {
    l.vof.as_ref().ok_or_else(|| config("vof", "this JSONC case states no vof block"))
}

/// The two phase names, phase 1 first.
pub fn phase_names(l: &LoweredCase) -> Result<[String; 2]> {
    Ok(block(l)?.names.clone())
}

/// The twin of `VofProperties::from_case`.
pub fn vof_properties(l: &LoweredCase) -> Result<VofProperties> {
    let props = block(l)?.props;
    props.validate().map_err(|e| config("vof", e))?;
    Ok(props)
}

/// The solver of `field`: the first rule that names it, else the default a
/// missing dictionary entry leaves. GAMG on `U` or `T` is refused by the
/// rule, with the dictionary route's substitute (SPEC-LIT 20.10).
fn solver_of(l: &LoweredCase, field: &str) -> Result<SolverControls> {
    let Some((pattern, c)) = l.solver_rule_for(field)? else {
        return Ok(SolverControls::default());
    };
    if field == "p_rgh" {
        return crate::vof::check_cartesian_mg(c, field);
    }
    let note = format!(
        "ofgpu-vof builds a GAMG hierarchy for p_rgh only (SPEC-LIT 20.10): {field} carries a ddt term, is \
         diagonally dominant, and is solved by PBiCGStab or PCG ({SEC})"
    );
    let key = |k: &str| format!("numerics.solvers[\"{pattern}\"].{k} (for {field})");
    if c.solver == LinearSolverKind::Gamg {
        return unsupported_note(
            &key("solver"),
            "GAMG",
            &["PBiCGStab", "PCG"],
            &note,
            "PBiCGStab with the diagonal preconditioner",
            SolverControls { solver: LinearSolverKind::PBiCGStab, precon: Preconditioner::Diagonal, ..c },
        );
    }
    if c.precon == Preconditioner::Gamg {
        return unsupported_note(
            &key("preconditioner"),
            "GAMG",
            &["none", "diagonal", "DIC", "DILU"],
            &note,
            "diagonal (Jacobi)",
            SolverControls { precon: Preconditioner::Diagonal, ..c },
        );
    }
    Ok(c)
}

/// The convection scheme of the pair `rho_key`, else `phi_key`, else
/// `default`; a `bounded` prefix is refused as the dictionary route refuses
/// it (SPEC-LIT 20.3, 20.7).
fn conservative_div(l: &LoweredCase, rho_key: &str, phi_key: &str) -> Result<crate::fv::DivScheme> {
    let key = [rho_key, phi_key].into_iter().find(|k| l.div_named(k).is_some());
    let conv = l.div_for(key.unwrap_or("default"));
    if conv.bounded {
        unsupported_note(
            &format!("numerics.div.{}", key.unwrap_or("default")),
            &format!("bounded {}", conv.scheme.describe()),
            &[],
            &format!(
                "the equation {rho_key} belongs to is in CONSERVATIVE form (SPEC-LIT 20.3, 20.7): the face sum of its \
                 mass flux is the other half of its ddt, not a spurious source, so the bounded correction would \
                 cancel the ddt term's own weight. Write the same entry without the bounded prefix ({SEC})"
            ),
            "the same scheme UNbounded, which is what the conservative form requires",
            (),
        )?;
    }
    Ok(conv.scheme)
}

/// The twin of `VofControls::from_case`: the defaults, then each stated key
/// in the order that reader takes the dictionary's.
pub fn vof_controls(l: &LoweredCase) -> Result<VofControls> {
    let v = block(l)?;
    let mut c = VofControls { p_solver: solver_of(l, "p_rgh")?, u_solver: solver_of(l, "U")?, ..Default::default() };
    c.n_correctors = l.algorithm.n_correctors as Label;
    c.n_non_orth_correctors = l.algorithm.n_non_orth_correctors as Label;
    c.momentum_predictor = l.algorithm.momentum_predictor;
    c.n_outer_correctors = Label::try_from(l.algorithm.n_outer_correctors).unwrap_or(Label::MAX);

    c.max_alpha_co = v.max_alpha_co.unwrap_or(c.max_alpha_co);
    c.max_sub_cycles = v.max_alpha_sub_cycles.unwrap_or(c.max_sub_cycles);
    c.n_limiter_iters = v.n_alpha_limiter_iters.unwrap_or(c.n_limiter_iters);
    if let Some(n) = v.n_alpha_sub_cycles {
        if n < 1 || n > c.max_sub_cycles {
            return Err(config(
                "vof.alpha.nAlphaSubCycles",
                format!(
                    "{n}; a prescribed count runs from 1 to maxAlphaSubCycles ({}). Omit it to derive the count from \
                     maxAlphaCo (SPEC-LIT 20.2)",
                    c.max_sub_cycles
                ),
            ));
        }
        c.n_alpha_sub_cycles = n;
    }
    c.interface_gravity = v.interface_gravity;
    c.u_relax = l.relax_for("U", c.u_relax);

    c.div_scheme = conservative_div(l, "div(rhoPhi,U)", "div(phi,U)")?;
    c.grad_u = l.grad;
    c.grad_p = l.grad;
    c.grad_alpha = l.grad;
    c.sn_grad = l.laplacian_sn_grad;
    c.ddt = l.turb.ddt;

    c.delta_t = l.run.delta_t;
    c.adjust_time_step = l.run.adjust_time_step;
    c.max_co = l.run.max_co.unwrap_or(c.max_co);
    c.max_delta_t = l.run.max_delta_t.unwrap_or(c.max_delta_t);

    c.validate().map_err(|e| config("numerics, run and vof.alpha", e))?;
    Ok(c)
}

/// The twin of `VofThermal::from_case`: `Some` iff the case states
/// `initial.T`.
pub fn vof_thermal(l: &LoweredCase, props: &VofProperties) -> Result<Option<VofThermal>> {
    let v = block(l)?;
    let Some([(cp1, kappa1), (cp2, kappa2)]) = v.cp_kappa else {
        return Ok(None);
    };
    let t = l.relax_for("T", 1.0);
    if t != 1.0 {
        unsupported_note(
            "numerics.relaxation.T",
            &t.to_string(),
            &["1"],
            &format!(
                "ofgpu-vof solves T once per step with no outer iteration, so an under-relaxed T would never catch up \
                 with its own equation (SPEC-LIT 20.7; {SEC})"
            ),
            "1 - no relaxation",
            (),
        )?;
    }
    let th = VofThermal {
        cp1,
        cp2,
        kappa1,
        kappa2,
        prt: v.prt,
        div_scheme: conservative_div(l, "div(rhoPhi,T)", "div(phi,T)")?,
        grad_t: l.grad,
        sn_grad: l.laplacian_sn_grad,
        t_solver: solver_of(l, "T")?,
        marangoni: v.marangoni.map(|m| MarangoniModel { sigma0: props.sigma, ..m }),
    };
    th.validate().map_err(|e| config("vof.phases, physics.fluid.Prt and vof.marangoni", e))?;
    Ok(Some(th))
}

/// The twin of `VofRas::from_case`; `None` without a `turbulence` block.
/// Call after any `-deltaT` override has been applied to `ctrl`.
pub fn vof_ras(l: &LoweredCase, props: &VofProperties, ctrl: &VofControls) -> Result<Option<VofRas>> {
    let Some(model) = l.turbulence_model.as_deref() else {
        return Ok(None);
    };
    let mut cc = l.to_case_controls();
    // SPEC-LIT 15.6: a stated Cmu reaches the wall functions as well as the
    // model, as `read_case_controls` has it for a dictionary case.
    cc.wall.cmu = crate::io::case::model_coeff(&cc, "Cmu", cc.wall.cmu);
    // `read_control_dict`'s two local-time-step entries, which a dictionary
    // case fills from the same maxCo and maxDeltaT; Euler reads neither.
    cc.turb.lts.co_max = l.run.max_co.unwrap_or(cc.turb.lts.co_max);
    cc.turb.lts.dt_max = l.run.max_delta_t.unwrap_or(cc.turb.lts.dt_max);
    let diss = if model.contains("Omega") { "omega" } else { "epsilon" };
    VofRas::from_controls(cc, model, l.relax_for("k", 1.0), l.relax_for(diss, 1.0), props, ctrl).map(Some)
}

/// The twin of `PhaseChangeModel::from_case`, validated at the lowering.
pub fn vof_phase_change(l: &LoweredCase) -> Result<Option<PhaseChangeModel>> {
    Ok(block(l)?.phase_change)
}

/// The closed tank and the liquid's expansion, 1/K (SPEC-LIT 20.21).
pub fn vof_gas_space(l: &LoweredCase) -> Result<(Option<GasSpace>, Option<f64>)> {
    let v = block(l)?;
    Ok((v.gas_space.clone(), v.beta))
}

/// The THINC controls `numerics.div` states, what
/// `ThincControls::from_case` reads from `divSchemes` (SPEC-LIT 20.13).
pub fn vof_thinc(l: &LoweredCase) -> Result<Option<ThincControls>> {
    Ok(block(l)?.thinc)
}

/// `vof.motion` (SPEC-LIT 20.14), the twin of `TankMotionSpec::from_case`.
pub fn vof_motion(l: &LoweredCase) -> Result<Option<TankMotionSpec>> {
    Ok(block(l)?.motion.clone())
}

/// The raw polyMesh of the case, for the SAME `build_host_mesh` the
/// dictionary route calls: [`LoweredCase::build_raw_mesh`], and on a wedge
/// (whose builder names its own patches) under the case's boundary names, as
/// [`LoweredCase::build_host_mesh`] names them.
pub fn vof_raw_mesh(l: &LoweredCase) -> Result<PolyMeshRaw> {
    let mut raw = l.build_raw_mesh()?;
    if l.wedge.is_some() && l.poly_mesh.is_none() {
        for (p, named) in raw.patches.iter_mut().zip(l.build_host_mesh()?.patches) {
            p.name = named.name;
        }
    }
    Ok(raw)
}

/// The start-time fields, as `run()` reads them from `0/`.
pub struct VofJsonFields {
    /// `alpha.<phase1>`.
    pub alpha: RawScalarField,
    pub u: RawVectorField,
    /// `initial.p` and the patches' `p`, which on this route ARE `p_rgh` in
    /// Pa (SPEC-LIT 20.5, 20.12).
    pub p_rgh: RawScalarField,
    pub t: Option<RawScalarField>,
    /// `k`, the dissipation field, `nut`, under RAS.
    pub turb: Option<[RawScalarField; 3]>,
    /// The cells each `initial.regions` entry selected.
    pub region_cells: Vec<usize>,
}

/// Build [`VofJsonFields`] on `hm`, the regions applied.
pub fn vof_fields(l: &LoweredCase, hm: &HostMesh) -> Result<VofJsonFields> {
    let n = hm.n_cells;
    let alpha = l.alpha_field.as_ref().ok_or_else(|| config("initial.alpha", "missing"))?;
    let mut f = VofJsonFields {
        alpha: alpha.to_raw(n),
        u: l.u_field.to_raw(n),
        p_rgh: l.p_field.to_raw(n),
        t: l.t_field.as_ref().map(|t| t.to_raw(n)),
        turb: None,
        region_cells: Vec::new(),
    };
    f.p_rgh.name = "p_rgh".to_string();
    f.p_rgh.dimensions = "[1 -1 -2 0 0 0 0]".to_string();
    // `JsonCase::lower` leaves `p` `zeroGradient` under an `empty` or
    // `symmetry` rule; the mesh decides those faces either way, and the
    // written file names the constraint, as the dictionary route's does.
    for (patch, spec) in &mut f.p_rgh.boundary {
        let kind = resolve_patch_rule(&l.patch_rules, patch)?.kind;
        if matches!(kind, PatchPresetKind::Empty | PatchPresetKind::Symmetry) {
            if let Some(of_alpha) = alpha.boundary.get(patch) {
                spec.clone_from(of_alpha);
            }
        }
    }
    if let Some(model) = &l.turbulence_model {
        let diss = if model.contains("Omega") { "omega" } else { "epsilon" };
        let get = |name: &str| {
            l.turbulence_field(name)
                .map(|x| x.to_raw(n))
                .ok_or_else(|| config(&format!("initial.{name}"), "missing; the turbulent run needs it"))
        };
        f.turb = Some([get("k")?, get(diss)?, get("nut")?]);
    }
    f.region_cells =
        l.apply_initial_regions_with_alpha(hm, &mut f.u, &mut f.p_rgh, f.t.as_mut(), &mut f.alpha)?;
    Ok(f)
}

// ==========================================================================
//  The group fixtures (SPEC-LIT 20.12's twin gates)
// ==========================================================================

/// One JSONC text and its dictionary twin per feature group, written once for
/// the library's tests and the driver's. Not an interface of the library.
#[doc(hidden)]
pub mod twin {
    use super::*;
    use crate::error::IoContext;
    use std::path::Path;

    /// G1 is the base; every other group is G1 with one feature.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Group {
        /// Phases (air by `nu`), sigma, every `vof.alpha` entry off its
        /// default, U relaxed, `linearUpwind`, PIMPLE, a fixed step.
        G1,
        /// The adaptive step.
        G1b,
        /// kEpsilon.
        G2,
        /// kOmegaSST.
        G2w,
        /// The energy equation and Marangoni.
        G3,
        /// Cavitation, Merkle.
        G4c,
        /// Lee's thermal model.
        G4L,
        /// The heat at the interface, with Schrage's kinetics (SPEC-LIT
        /// 20.16).
        G4H,
        /// `p_rgh` by GAMG.
        G5,
        /// Two outer passes with backward.
        G6,
        /// THINC, with no compression coefficient on either side.
        G7,
        /// A tank that sways and rolls (SPEC-LIT 20.14).
        G8,
    }

    impl Group {
        pub const ALL: [Self; 12] = [
            Self::G1,
            Self::G1b,
            Self::G2,
            Self::G2w,
            Self::G3,
            Self::G4c,
            Self::G4L,
            Self::G4H,
            Self::G5,
            Self::G6,
            Self::G7,
            Self::G8,
        ];

        fn energy(self) -> bool {
            matches!(self, Self::G3 | Self::G4L | Self::G4H)
        }

        /// The model, its dissipation field, that field's dimensions, start
        /// value and wall type.
        fn ras(self) -> Option<(&'static str, &'static str, &'static str, &'static str, &'static str)> {
            match self {
                Self::G2 => Some(("kEpsilon", "epsilon", "[0 2 -3 0 0 0 0]", "1e-5", "epsilonWallFunction")),
                Self::G2w => {
                    Some(("kOmegaSST", "omega", "[0 0 -1 0 0 0 0]", "1.1111111111111112", "omegaWallFunction"))
                }
                _ => None,
            }
        }
    }

    /// The G1 text: the base the refusal tables mutate.
    pub fn base_json() -> String {
        json_text(Group::G1)
    }

    /// The group's JSONC case, 20 x 30 x 1 cells of the generated damBreak.
    pub fn json_text(g: Group) -> String {
        let en = g.energy();
        let (cp1, cp2) =
            if en { (r#", "cp": 1, "kappa": 1000"#, r#", "cp": 1, "kappa": 1"#) } else { ("", "") };
        let block = match g {
            Group::G3 => ",\n    \"marangoni\": { \"dSigmaDT\": -5e-4, \"T0\": 350 }",
            Group::G4c => {
                ",\n    \"phaseChange\": { \"model\": \"Merkle\", \"pSat\": 1000, \"UInf\": 1, \"tInf\": 0.001, \
                 \"Cc\": 1e-7, \"Cv\": 2e-11 }"
            }
            Group::G4L => {
                ",\n    \"phaseChange\": { \"model\": \"Lee\", \"TSat\": 350, \"latentHeat\": 1e5, \"rEvap\": 1e-4, \
                 \"rCond\": 1e-4 }"
            }
            Group::G4H => {
                ",\n    \"phaseChange\": { \"model\": \"InterfaceHeat\", \"TSat\": 350, \"latentHeat\": 3e6, \
                 \"kinetics\": \"Schrage\", \"sigma\": 0.5, \"molarMass\": 0.02, \"pRef\": 1e5 }"
            }
            Group::G8 => {
                ",\n    \"interfaceGravity\": \"sharp\", \"motion\": { \"centre\": [0.125, 0.01, 0], \"rampTime\": 0.002, \
                 \"translation\": { \"x\": [ { \"amplitude\": 0.0001, \"period\": 0.02, \"phase\": 90 } ] }, \
                 \"rotation\": { \"z\": [ { \"amplitude\": 3, \"period\": 0.2 }, { \"amplitude\": 1, \
                 \"period\": 0.15 } ] } }"
            }
            _ => "",
        };
        // (block, wall rule, atmosphere rule, initial, div, solver rule)
        let ras = g.ras().map(|(model, diss, _, v, wall)| {
            [
                format!(
                    "  \"turbulence\": {{ \"kind\": \"RAS\", \"model\": \"{model}\", \
                     \"wallFunctions\": {{ \"kappa\": 0.41, \"E\": 9.8 }} }},\n"
                ),
                format!(
                    ",\n      \"k\": {{ \"type\": \"kqRWallFunction\", \"value\": 1e-4 }}, \
                     \"{diss}\": {{ \"type\": \"{wall}\", \"value\": {v} }}, \
                     \"nut\": {{ \"type\": \"nutkWallFunction\", \"value\": 0 }}"
                ),
                format!(
                    ",\n      \"k\": {{ \"type\": \"zeroGradient\" }}, \"{diss}\": {{ \"type\": \"zeroGradient\" }}, \
                     \"nut\": {{ \"type\": \"calculated\", \"value\": 0 }}"
                ),
                format!(", \"k\": 1e-4, \"{diss}\": {v}, \"nut\": 0"),
                format!(", \"div(phi,k)\": \"Gauss upwind\", \"div(phi,{diss})\": \"Gauss upwind\""),
                ",\n      { \"match\": \"(k|epsilon|omega)\", \"solver\": \"PBiCGStab\", \"preconditioner\": \
                 \"diagonal\", \"tolerance\": 1e-08, \"relTol\": 0, \"maxIter\": 200 }"
                    .to_string(),
            ]
        });
        let [turbulence, wall_ras, atm_ras, initial_ras, div_ras, solver_ras] = ras.unwrap_or_default();
        let (left_t, wall_t) = if en {
            (
                ",\n      \"T\": { \"type\": \"fixedValue\", \"value\": 400 }",
                ",\n      \"T\": { \"type\": \"zeroGradient\" }",
            )
        } else {
            ("", "")
        };
        let initial_t = if en { ", \"T\": 300" } else { "" };
        let div_t = if en { ", \"div(rhoPhi,T)\": \"Gauss upwind\"" } else { "" };
        let (outer, ddt) = if g == Group::G6 { (", \"outerCorrectors\": 2", "backward") } else { ("", "Euler") };
        let p_solver = if g == Group::G5 {
            r#""solver": "GAMG", "preconditioner": "diagonal", "gamg": { "smoother": "l1Jacobi" }"#
        } else {
            r#""solver": "PBiCGStab", "preconditioner": "DIC""#
        };
        let (c_alpha, div_alpha) = if g == Group::G7 {
            ("", ", \"div(phi,alpha.water)\": \"Gauss THINC 2\"")
        } else {
            ("\"cAlpha\": 0.8, ", "")
        };
        let adaptive = if g == Group::G1b { ", \"adjustTimeStep\": true, \"maxCo\": 0.5" } else { "" };
        format!(
            r#"{{
  "name": "damBreakTwin",
  "mesh": {{
    "kind": "cartesian",
    "bounds": {{ "min": [0, 0, 0], "max": [0.25, 0.15, 0.0025] }},
    "cells": [20, 30, 1],
    "boundaries": {{
      "xmin": "leftWall", "xmax": "rightWall", "ymin": "lowerWall",
      "ymax": "atmosphere", "zmin": "back", "zmax": "front"
    }}
  }},
  "physics": {{
    "gravity": [0, -9.81, 0],
    "fluid": {{ "nu": 1e-6, "Pr": 0.71, "Prt": 0.85, "TRef": 300 }},
    "buoyancy": "densityRatio"
  }},
  "vof": {{
    "phases": [
      {{ "name": "water", "rho": 998.2, "mu": 1.002e-03{cp1} }},
      {{ "name": "air", "rho": 1.2, "nu": 1.5e-05{cp2} }}
    ],
    "sigma": 0.0728,
    "alpha": {{
      {c_alpha}"nAlphaSubCycles": 2, "nAlphaLimiterIters": 2,
      "maxAlphaCo": 0.4, "maxAlphaSubCycles": 50
    }}{block}
  }},
{turbulence}  "patches": [
    {{ "match": "back|front", "kind": "empty" }},
    {{
      "match": "atmosphere", "kind": "open",
      "p": {{ "type": "fixedValue", "value": 0 }}{atm_ras}
    }},
    {{ "match": "leftWall", "kind": "wall"{left_t}{wall_ras} }},
    {{ "match": ".*", "kind": "wall"{wall_t}{wall_ras} }}
  ],
  "initial": {{
    "U": [0, 0, 0], "p": 0, "alpha": 0{initial_t}{initial_ras},
    "regions": [ {{ "box": {{ "min": [0, 0, -1], "max": [0.05, 0.1, 1] }}, "alpha": 1 }} ]
  }},
  "numerics": {{
    "algorithm": {{ "kind": "PIMPLE", "correctors": 2{outer} }},
    "ddt": "{ddt}",
    "div": {{
      "default": "Gauss upwind",
      "div(rhoPhi,U)": "Gauss linearUpwind grad(U)"{div_alpha}{div_t}{div_ras}
    }},
    "grad": "Gauss linear",
    "laplacian": {{ "snGrad": "uncorrected", "nonOrthogonalCorrectors": 0 }},
    "relaxation": {{ "U": 0.9 }},
    "solvers": [
      {{ "match": "p_rgh", {p_solver}, "tolerance": 1e-09, "relTol": 0.001, "maxIter": 2000 }},
      {{ "match": "U", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-08, "relTol": 0, "maxIter": 200 }}{solver_ras}
    ]
  }},
  "run": {{ "endTime": 0.004, "deltaT": 0.0005, "maxDeltaT": 0.001{adaptive} }}
}}
"#
        )
    }

    /// The first `from` of `dir/file` turned into `to`; an error when the
    /// generator's text is no longer the one the edit was written against.
    pub fn edit(dir: &Path, file: &str, from: &str, to: &str) -> Result<()> {
        let p = dir.join(file);
        let text = std::fs::read_to_string(&p).path(&p)?;
        if !text.contains(from) {
            return Err(Error::Config(format!("twin: {file} does not contain {from:?}")));
        }
        std::fs::write(&p, text.replacen(from, to, 1)).path(&p)
    }

    /// One `0/<name>` scalar field, uniform inside, `body` per patch.
    fn field_file(name: &str, dims: &str, internal: &str, bodies: [&str; 6]) -> String {
        let patches: String = ["atmosphere", "back", "front", "leftWall", "lowerWall", "rightWall"]
            .iter()
            .zip(bodies)
            .map(|(p, b)| format!("    {p}\n    {{\n        {b}\n    }}\n"))
            .collect();
        format!(
            "FoamFile\n{{\n    format      ascii;\n    class       volScalarField;\n    location    \"0\";\n    \
             object      {name};\n}}\n\ndimensions      {dims};\n\ninternalField   uniform {internal};\n\n\
             boundaryField\n{{\n{patches}}}\n"
        )
    }

    /// Write the group's case directory into `dir`: the generated damBreak
    /// (20 x 30 x 1) with the group's dictionary edits, on the mesh of the
    /// JSONC case.
    ///
    /// Three edits are there because JSONC states the condition its own way:
    /// the atmosphere's `U` is `inletOutlet` (JSONC has no
    /// `pressureInletOutletVelocity`), its closure fields are `zeroGradient`
    /// (JSONC's closure conditions have no `inletOutlet`), and a `noSlip`
    /// wall carries the `value` the lowering writes. The polyMesh is the
    /// JSONC's because the generator computes its bounds (`3.0 * 0.05` is
    /// 0.15000000000000002) where a JSONC case states them.
    pub fn write_dictionary_twin(g: Group, dir: &Path) -> Result<()> {
        use crate::blockgen::{write_case, CaseKind};
        write_case(dir, CaseKind::DamBreak, 20, 30, 1)?;
        let l = lower_for_vof(&crate::io::case_json::read_case_jsonc_str(&json_text(g), "twin")?)?;
        crate::io::polymesh::write_poly_mesh_raw(&dir.join("constant").join("polyMesh"), &vof_raw_mesh(&l)?)?;

        let (tp, sol, sch, cd) =
            ("constant/transportProperties", "system/fvSolution", "system/fvSchemes", "system/controlDict");
        let edit = |file: &str, from: &str, to: &str| edit(dir, file, from, to);
        edit(
            "0/U",
            "        type            pressureInletOutletVelocity;\n",
            "        type            inletOutlet;\n        inletValue      uniform (0 0 0);\n",
        )?;
        for w in ["leftWall", "lowerWall", "rightWall"] {
            let head = format!("    {w}\n    {{\n        type            noSlip;\n");
            edit("0/U", &head, &format!("{head}        value           uniform (0 0 0);\n"))?;
        }
        edit(tp, "mu              [1 -1 -1 0 0 0 0] 1.8e-05;", "nu              [0 2 -1 0 0 0 0] 1.5e-05;")?;
        edit(cd, "endTime         0.5;", "endTime         0.004;")?;
        edit(cd, "deltaT          0.0002;", "deltaT          0.0005;")?;
        edit(sol, "    nCorrectors     3;", "    nCorrectors     2;")?;
        edit(sol, "    cAlpha          1;", "    cAlpha          0.8;")?;
        edit(sol, "    maxAlphaCo      0.5;", "    maxAlphaCo      0.4;")?;
        edit(sol, "    maxAlphaSubCycles 100;", "    maxAlphaSubCycles 50;\n    nAlphaSubCycles 2;")?;
        edit(sol, "    nAlphaLimiterIters 3;", "    nAlphaLimiterIters 2;")?;
        edit(sol, "        U               1;", "        U               0.9;")?;
        let rho_u = "div(rhoPhi,U)    Gauss linearUpwind grad(U);";
        edit(sch, "div(rhoPhi,U)    Gauss upwind;", rho_u)?;

        let append = |block: &str| -> Result<()> {
            let p = dir.join(tp);
            let text = std::fs::read_to_string(&p).path(&p)?;
            std::fs::write(&p, format!("{text}\n{block}")).path(&p)
        };
        let empty = "type            empty;";
        let zg = "type            zeroGradient;";
        if g.energy() {
            edit(tp, "1.002e-03;", "1.002e-03;\n    cp              1;\n    kappa           1000;")?;
            edit(tp, "1.5e-05;", "1.5e-05;\n    cp              1;\n    kappa           1;")?;
            edit(sch, rho_u, &format!("{rho_u}\n    div(rhoPhi,T)    Gauss upwind;"))?;
            let atm = "type            inletOutlet;\n        inletValue      uniform 300;\n        value           uniform 300;";
            let hot = "type            fixedValue;\n        value           uniform 400;";
            let t = field_file("T", "[0 0 0 1 0 0 0]", "300", [atm, empty, empty, hot, zg, zg]);
            let p = dir.join("0").join("T");
            std::fs::write(&p, t).path(&p)?;
        }
        if let Some((model, diss, dims, v, wall)) = g.ras() {
            let p = dir.join("constant").join("momentumTransport");
            std::fs::write(&p, format!("simulationType RAS;\nRAS {{ model {model}; turbulence on; }}\n")).path(&p)?;
            edit(
                sch,
                rho_u,
                &format!("{rho_u}\n    div(phi,k)      Gauss upwind;\n    div(phi,{diss}) Gauss upwind;"),
            )?;
            edit(
                sol,
                "    U\n    {",
                "    \"(k|epsilon|omega)\"\n    {\n        solver          PBiCGStab;\n        preconditioner  \
                 diagonal;\n        tolerance       1e-08;\n        relTol          0;\n        maxIter         \
                 200;\n    }\n\n    U\n    {",
            )?;
            let of = |ty: &str, v: &str| format!("type            {ty};\n        value           uniform {v};");
            for (name, dims, v, wall, atm) in [
                ("k", "[0 2 -2 0 0 0 0]", "1e-4", "kqRWallFunction", zg.to_string()),
                (diss, dims, v, wall, zg.to_string()),
                ("nut", "[0 2 -1 0 0 0 0]", "0", "nutkWallFunction", of("calculated", "0")),
            ] {
                let w = of(wall, v);
                let p = dir.join("0").join(name);
                std::fs::write(&p, field_file(name, dims, v, [&atm, empty, empty, &w, &w, &w])).path(&p)?;
            }
        }
        match g {
            Group::G1 | Group::G2 | Group::G2w => {}
            Group::G7 => {
                edit(sol, "    cAlpha          0.8;\n", "")?;
                edit(sch, rho_u, &format!("{rho_u}\n    div(phi,alpha.water) Gauss THINC 2;"))?;
            }
            Group::G8 => {
                edit(sol, "    nAlphaLimiterIters 2;", "    nAlphaLimiterIters 2;\n    interfaceGravity sharp;")?;
                let p = dir.join(crate::tank_motion::TANK_MOTION_DICT);
                std::fs::write(
                    &p,
                    "centre (0.125 0.01 0);\nrampTime 0.002;\ntranslation\n{\n    x ( { amplitude 0.0001; period \
                     0.02; phase 90; } );\n}\nrotation\n{\n    z ( { amplitude 3; period 0.2; } { amplitude 1; \
                     period 0.15; } );\n}\n",
                )
                .path(&p)?;
            }
            Group::G1b => edit(cd, "deltaT          0.0005;", "deltaT          0.0005;\nadjustTimeStep  yes;\nmaxCo           0.5;")?,
            Group::G3 => append("dSigmaDT -5e-4;\nT0 350;\n")?,
            Group::G4c => append(
                "phaseChangeModel Merkle;\npSat 1000;\nMerkleCoeffs\n{\n    UInf 1;\n    tInf 0.001;\n    Cc 1e-7;\n    \
                 Cv 2e-11;\n}\n",
            )?,
            Group::G4L => append(
                "phaseChangeModel Lee;\nLeeCoeffs\n{\n    TSat 350;\n    latentHeat 1e5;\n    rEvap 1e-4;\n    rCond \
                 1e-4;\n}\n",
            )?,
            Group::G4H => append(
                "phaseChangeModel InterfaceHeat;\nInterfaceHeatCoeffs\n{\n    TSat 350;\n    latentHeat 3e6;\n    \
                 kinetics Schrage;\n    sigma 0.5;\n    molarMass 0.02;\n    pRef 1e5;\n}\n",
            )?,
            Group::G5 => edit(
                sol,
                "        solver          PBiCGStab;\n        preconditioner  DIC;",
                "        solver          GAMG;\n        smoother        l1Jacobi;",
            )?,
            Group::G6 => {
                edit(sol, "    nCorrectors     2;", "    nCorrectors     2;\n    nOuterCorrectors 2;")?;
                edit(
                    sch,
                    "ddtSchemes\n{\n    default         Euler;",
                    "ddtSchemes\n{\n    default         backward;",
                )?;
            }
        }
        Ok(())
    }
}

// ==========================================================================
//  Tests (SPEC-LIT 20.12): host only, both builds
// ==========================================================================

#[cfg(test)]
mod tests {
    use super::twin::{base_json, json_text, write_dictionary_twin, Group};
    use super::*;
    use crate::io::case::model_coeff;
    use crate::io::case_json::read_case_jsonc_str;
    use crate::io::contract::{permissive_test_guard, reset_warnings, set_permissive};
    use crate::io::fields::{read_scalar_field, read_vector_field};
    use crate::io::polymesh::{build_host_mesh, read_poly_mesh};
    use serde_json::{json, Value};
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    const SECTION: &str = "20.12";

    fn lower_text(text: &str) -> Result<LoweredCase> {
        lower_for_vof(&read_case_jsonc_str(text, "test")?)
    }

    /// Everything the driver takes from a case, as `Debug` text by name.
    type Snapshot = BTreeMap<&'static str, String>;

    fn put_ras(s: &mut Snapshot, r: &Option<VofRas>) {
        let text = r.as_ref().map(|r| {
            format!(
                "selection: {:?}, nu: {:?}, turb: {:?}, wall: {:?}, model_name: {:?}, c1: {:?}",
                r.selection,
                r.nu,
                r.cc.turb,
                r.cc.wall,
                r.cc.model_name,
                model_coeff(&r.cc, "C1", -1.0)
            )
        });
        s.insert("ras", text.unwrap_or_else(|| "None".into()));
    }

    fn put_mesh(s: &mut Snapshot, raw: &PolyMeshRaw) {
        s.insert("points", format!("{:?}", raw.points));
        s.insert("faces", format!("{:?} {:?} {:?}", raw.faces, raw.owner, raw.neighbour));
        s.insert("patches", format!("{:?}", raw.patches));
    }

    fn closed((space, beta): (Option<GasSpace>, Option<f64>)) -> String {
        let of = space.map(|s| (s.pressure, s.vent));
        format!("pressure: {:?}, vent: {:?}, beta: {beta:?}", of.map(|o| o.0), of.and_then(|o| o.1))
    }

    fn snapshot(text: &str) -> Result<Snapshot> {
        let l = lower_text(text)?;
        let mut s = Snapshot::new();
        let raw = vof_raw_mesh(&l)?;
        put_mesh(&mut s, &raw);
        let hm = build_host_mesh(&raw)?;
        let (props, ctrl) = (vof_properties(&l)?, vof_controls(&l)?);
        s.insert("names", format!("{:?}", phase_names(&l)?));
        s.insert("props", format!("{props:?}"));
        s.insert("controls", format!("{ctrl:?}"));
        s.insert("thermal", format!("{:?}", vof_thermal(&l, &props)?));
        put_ras(&mut s, &vof_ras(&l, &props, &ctrl)?);
        s.insert("phase_change", format!("{:?}", vof_phase_change(&l)?));
        s.insert("closed", closed(vof_gas_space(&l)?));
        s.insert("thinc", format!("{:?}", vof_thinc(&l)?));
        s.insert("motion", format!("{:?}", vof_motion(&l)?));
        let f = vof_fields(&l, &hm)?;
        s.insert("alpha", format!("{:?}", f.alpha));
        s.insert("U", format!("{:?}", f.u));
        s.insert("p_rgh", format!("{:?}", f.p_rgh));
        s.insert("T", format!("{:?}", f.t));
        s.insert("turb", format!("{:?}", f.turb));
        s.insert("run", format!("end_time: {:?}, write_interval: {:?}", l.run.end_time, l.run.end_time));
        Ok(s)
    }

    /// The same snapshot from a case directory, through the readers
    /// `ofgpu-vof` calls.
    fn dictionary_snapshot(dir: &Path) -> Result<Snapshot> {
        let mut s = Snapshot::new();
        let raw = read_poly_mesh(dir)?;
        put_mesh(&mut s, &raw);
        let n = build_host_mesh(&raw)?.n_cells;
        let start = dir.join("0");
        let energy = start.join("T").exists();
        let props =
            if energy { VofProperties::from_case_with_energy(dir)? } else { VofProperties::from_case(dir)? };
        let ctrl = VofControls::from_case(dir)?;
        let names = crate::vof::phase_names(dir)?;
        s.insert("names", format!("{names:?}"));
        s.insert("props", format!("{props:?}"));
        s.insert("controls", format!("{ctrl:?}"));
        s.insert("thermal", format!("{:?}", VofThermal::from_case(dir, &props, &start)?));
        let ras = VofRas::from_case(dir, &props, &ctrl)?;
        put_ras(&mut s, &ras);
        let mut change = PhaseChangeModel::from_case(dir, &props)?;
        s.insert("closed", closed(crate::vof_gas_space::of_directory(dir, &props, None, &mut change)?));
        s.insert("phase_change", format!("{change:?}"));
        s.insert("thinc", format!("{:?}", ThincControls::from_case(dir, &names[0])?));
        s.insert("motion", format!("{:?}", TankMotionSpec::from_case(dir)?));
        let scalar = |name: &str| read_scalar_field(&start.join(name), n);
        s.insert("alpha", format!("{:?}", scalar(&format!("alpha.{}", names[0]))?));
        s.insert("U", format!("{:?}", read_vector_field(&start.join("U"), n)?));
        s.insert("p_rgh", format!("{:?}", scalar("p_rgh")?));
        s.insert("T", format!("{:?}", if energy { Some(scalar("T")?) } else { None }));
        let turb = match &ras {
            Some(r) => Some([scalar("k")?, scalar(r.dissipation())?, scalar("nut")?]),
            None => None,
        };
        s.insert("turb", format!("{turb:?}"));
        let cd = crate::io::FoamDict::read(&dir.join("system").join("controlDict"))?;
        let end = cd.scalar("endTime", 1.0);
        s.insert("run", format!("end_time: {end:?}, write_interval: {end:?}"));
        Ok(s)
    }

    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ofgpu_case_vof_{}_{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).expect("scratch dir");
        d
    }

    /// L-J1 (D): every group lowers to the values the dictionary route reads.
    #[test]
    fn each_group_lowers_to_what_the_dictionary_route_reads() {
        let _g = permissive_test_guard();
        set_permissive(false);
        for g in Group::ALL {
            let dir = scratch(&format!("{g:?}"));
            write_dictionary_twin(g, &dir).unwrap_or_else(|e| panic!("{g:?}: the twin: {e}"));
            let d = dictionary_snapshot(&dir).unwrap_or_else(|e| panic!("{g:?}: the dictionary route: {e}"));
            let j = snapshot(&json_text(g)).unwrap_or_else(|e| panic!("{g:?}: the JSONC route: {e}"));
            assert_eq!(d.keys().collect::<Vec<_>>(), j.keys().collect::<Vec<_>>());
            for (name, a) in &d {
                let b = &j[name];
                let at = a.bytes().zip(b.bytes()).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
                let show = |t: &str| t.chars().skip(at.saturating_sub(60)).take(160).collect::<String>();
                assert!(a == b, "{g:?}: {name} differs\n  dictionary ...{}\n  JSONC      ...{}", show(a), show(b));
            }
            println!("[20.12] L-J1 {g:?} identical");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    // ----------------------------------------------------------------------
    //  L-J2: the key table
    // ----------------------------------------------------------------------

    /// `text` with each pointer set (objects on the way must exist).
    fn with(text: &str, edits: &[(&str, Value)]) -> String {
        let mut v: Value = serde_json::from_str(text).expect("the group text is plain JSON");
        for (ptr, to) in edits {
            let (parent, leaf) = ptr.rsplit_once('/').expect("a pointer");
            let leaf = leaf.replace("~1", "/").replace("~0", "~");
            match v.pointer_mut(parent).unwrap_or_else(|| panic!("no {parent}")) {
                Value::Object(m) if to.is_null() => {
                    m.remove(&leaf);
                }
                Value::Object(m) => {
                    m.insert(leaf, to.clone());
                }
                Value::Array(a) => match leaf.parse::<usize>() {
                    Ok(i) => a[i] = to.clone(),
                    Err(_) => a.push(to.clone()),
                },
                _ => panic!("{parent} is not a container"),
            }
        }
        v.to_string()
    }

    /// The text of `field` in a `Debug` text: from after `field: ` to the
    /// next comma (or closing brace) at its own depth.
    fn field_of<'a>(debug: &'a str, field: &str) -> &'a str {
        if field.is_empty() {
            return debug;
        }
        let pat = format!("{field}: ");
        let at = debug
            .match_indices(&pat)
            .map(|(i, _)| i)
            .find(|i| *i == 0 || !debug.as_bytes()[i - 1].is_ascii_alphanumeric() && debug.as_bytes()[i - 1] != b'_')
            .unwrap_or_else(|| panic!("no field {field} in {}", &debug[..debug.len().min(400)]));
        let rest = &debug[at + pat.len()..];
        let mut depth = 0;
        for (i, c) in rest.char_indices() {
            match c {
                '{' | '(' | '[' => depth += 1,
                '}' | ')' | ']' if depth == 0 => return &rest[..i],
                '}' | ')' | ']' => depth -= 1,
                ',' if depth == 0 => return &rest[..i],
                _ => {}
            }
        }
        rest
    }

    enum Then {
        /// Honoured: this field of this snapshot entry changes.
        Moves(&'static str, &'static str),
        /// Accepted, and the run is the same (one meaning, a printed line or
        /// metadata).
        Same,
        /// Refused in both modes, the text naming the first key given.
        Refused(&'static str),
        /// Refused; under `-permissive` the entry is what it is without the
        /// edit.
        Noted(&'static str),
        /// Refused; under `-permissive` the entry is this text.
        NotedAs(&'static str, &'static str),
        /// The refusal is in the driver; the test that holds it.
        Elsewhere(&'static str),
    }
    use Then::*;

    type Check = (Group, Vec<(&'static str, Value)>, Then);

    /// One entry per row of SPEC-LIT 20.12's key table, in its order.
    #[rustfmt::skip]
    fn key_table() -> Vec<(&'static str, Vec<Check>)> {
        use Group::*;
        let one = |g: Group, ptr: &'static str, v: Value, then: Then| vec![(g, vec![(ptr, v)], then)];
        let bc = |t: &str, v: Value| json!({ "type": t, "value": v });
        let sst = || json!({ "kind": "RAS", "model": "realizableKE", "wallFunctions": { "kappa": 0.41, "E": 9.8 } });
        let region = |k: &str, v: Value| json!({ "box": { "min": [0, 0, -1], "max": [0.05, 0.1, 1] }, "alpha": 1, k: v });
        // Nitrogen in a closed tank, by its name or by what one can state of it.
        let closes = |space: Value, named: bool| {
            let mut v = vec![("/vof/gasSpace", space)];
            if named {
                v.extend([("/vof/fluid", json!("nitrogen")), ("/vof/pressure", json!(101325)), ("/vof/phases/1/rho", Value::Null)]);
                v.push(("/vof/phaseChange", json!({ "model": "InterfaceHeat" })));
            } else {
                v.extend([("/vof/phases/1/rho", json!(4.61)), ("/vof/phases/1/cp", json!(1124))]);
                v.push(("/vof/phaseChange", json!({ "model": "InterfaceHeat", "TSat": 77.355, "latentHeat": 199180 })));
            }
            v
        };
        let rule = |m: &str, s: &str, p: &str| json!({ "match": m, "solver": s, "preconditioner": p, "tolerance": 1e-6 });
        vec![
            ("$schema", one(G1, "/$schema", json!("../docs/schema/case-1.json"), Same)),
            ("name", one(G1, "/name", json!("another"), Same)),
            ("mesh.*", vec![
                (G1, vec![("/mesh/bounds/max", json!([0.5, 0.15, 0.0025]))], Moves("points", "")),
                (G1, vec![("/mesh/cells", json!([20, 15, 1]))], Moves("faces", "")),
            ]),
            ("physics.gravity", one(G1, "/physics/gravity", json!([0, -1.62, 0]), Moves("props", "g"))),
            ("physics.buoyancy", one(G1, "/physics/buoyancy", json!("boussinesq"), Refused("physics.buoyancy"))),
            ("physics.fluid.nu", one(G1, "/physics/fluid/nu", json!(1e-3), Same)),
            ("physics.fluid.Pr", one(G3, "/physics/fluid/Pr", json!(7.0), Same)),
            ("physics.fluid.TRef", one(G3, "/physics/fluid/TRef", json!(350), Same)),
            ("physics.fluid.Prt", vec![
                (G3, vec![("/physics/fluid/Prt", json!(0.5))], Moves("thermal", "prt")),
                (G1, vec![("/physics/fluid/Prt", json!(0.5))], Same),
            ]),
            ("physics.fluid.PrtModel", one(G3, "/physics/fluid/PrtModel", json!("constant"), Refused("physics.fluid.PrtModel"))),
            ("physics.fluid.rheology", one(G1, "/physics/fluid/rheology", json!({ "model": "Newtonian" }), Refused("physics.fluid.rheology"))),
            ("physics.fluid.beta", one(G1, "/physics/fluid/beta", json!(2e-4), Refused("physics.fluid.beta"))),
            ("physics.compressible", one(G1, "/physics/compressible", json!({ "gamma": 1.4, "W": 0.029, "viscosity": { "model": "const", "mu": 0 }, "pOperating": 1e5 }), Refused("physics.compressible"))),
            ("vof", one(G1, "/vof", Value::Null, Refused("vof"))),
            ("vof.fluid", vec![
                (G1, vec![("/vof/fluid", json!("nitrogen")), ("/vof/pressure", json!(101325)), ("/vof/sigma", Value::Null)], Moves("props", "sigma")),
                (G1, vec![("/vof/fluid", json!("helium")), ("/vof/pressure", json!(101325))], Refused("vof.fluid")),
                (G1, vec![("/vof/fluid", json!("nitrogen"))], Refused("vof.pressure")),
            ]),
            ("vof.pressure", vec![
                (G4H, vec![("/vof/fluid", json!("nitrogen")), ("/vof/pressure", json!(3e5)), ("/vof/phaseChange/TSat", Value::Null)], Moves("phase_change", "t_sat")),
                (G1, vec![("/vof/pressure", json!(101325))], Refused("vof.pressure")),
                (G1, vec![("/vof/fluid", json!("nitrogen")), ("/vof/pressure", json!(1000))], Refused("vof.pressure")),
            ]),
            ("vof.phases", one(G1, "/vof/phases/-", json!({ "name": "oil", "rho": 900, "mu": 0.1 }), Refused("vof.phases"))),
            ("vof.phases[].name", vec![
                (G1, vec![("/vof/phases/0/name", json!("oil"))], Moves("names", "")),
                (G1, vec![("/vof/phases/0/name", json!("oil"))], Moves("alpha", "name")),
                (G1, vec![("/vof/phases/1/name", json!("water"))], Refused("vof.phases[1].name")),
                (G1, vec![("/vof/phases/0/name", json!(""))], Refused("vof.phases[0].name")),
                (G1, vec![("/vof/phases/0/name", json!("a/b"))], Refused("vof.phases[0].name")),
                (G1, vec![("/vof/phases/1/name", json!("two words"))], Refused("vof.phases[1].name")),
            ]),
            ("vof.phases[].rho", vec![
                (G1, vec![("/vof/phases/0/rho", json!(800))], Moves("props", "rho1")),
                (G1, vec![("/vof/phases/1/rho", json!(0))], Refused("vof.phases[1].rho")),
            ]),
            ("vof.phases[].mu", vec![
                (G1, vec![("/vof/phases/0/mu", json!(0.1))], Moves("props", "mu1")),
                (G1, vec![("/vof/phases/1/mu", json!(1.8e-5))], Refused("vof.phases[1]")),
            ]),
            ("vof.phases[].nu", vec![
                (G1, vec![("/vof/phases/1/nu", json!(1e-4))], Moves("props", "mu2")),
                (G1, vec![("/vof/phases/1/nu", Value::Null)], Refused("vof.phases[1]")),
            ]),
            ("vof.phases[].cp", vec![
                (G3, vec![("/vof/phases/0/cp", json!(2))], Moves("thermal", "cp1")),
                (G3, vec![("/vof/phases/1/cp", Value::Null)], Refused("vof.phases[1].cp")),
                (G1, vec![("/vof/phases/0/cp", json!(2))], Noted("thermal")),
            ]),
            ("vof.phases[].kappa", vec![
                (G3, vec![("/vof/phases/1/kappa", json!(2))], Moves("thermal", "kappa2")),
                (G1, vec![("/vof/phases/1/kappa", json!(2))], Noted("thermal")),
            ]),
            ("vof.phases[].beta", vec![
                (G4H, vec![("/vof/buoyancy", json!(true)), ("/vof/phases/0/beta", json!(1e-3))], Moves("closed", "beta")),
                (G4H, vec![("/vof/phases/0/beta", json!(1e-3))], Refused("vof.phases[0].beta")),
                (G4H, vec![("/vof/buoyancy", json!(true)), ("/vof/phases/0/beta", json!(-1))], Refused("vof.phases[0].beta")),
                (G4H, vec![("/vof/buoyancy", json!(true)), ("/vof/phases/0/beta", json!(1e-3)), ("/vof/phases/1/beta", json!(1e-3))], Refused("vof.phases[1].beta")),
            ]),
            ("vof.buoyancy", vec![
                (G4H, vec![("/vof/buoyancy", json!(true)), ("/vof/phases/0/beta", json!(0))], Moves("closed", "beta")),
                (G4H, vec![("/vof/buoyancy", json!(true))], Refused("vof.phases[0].beta")),
                (G1, vec![("/vof/buoyancy", json!(true)), ("/vof/phases/0/beta", json!(1e-3))], Refused("vof.buoyancy")),
            ]),
            ("vof.gasSpace.pressure", vec![
                (G4H, closes(json!({ "pressure": 101325 }), false), Moves("closed", "pressure")),
                (G4H, closes(json!({}), false), Refused("vof.gasSpace.pressure")),
                (G4H, closes(json!({ "pressure": 0 }), false), Refused("vof.gasSpace.pressure")),
                (G4H, closes(json!({ "pressure": 101325 }), true), Refused("vof.gasSpace.pressure")),
                (G1, vec![("/vof/gasSpace", json!({ "pressure": 101325 }))], Refused("vof.gasSpace")),
            ]),
            ("vof.gasSpace.vent.setPressure", vec![
                (G4H, closes(json!({ "vent": { "setPressure": 110000 } }), true), Moves("closed", "vent")),
                (G4H, closes(json!({ "vent": { "setPressure": 100000 } }), true), Refused("vof.gasSpace.vent.setPressure")),
                (G4H, closes(json!({ "vent": { "setPressure": 9e6 } }), true), Refused("vof.gasSpace.vent.setPressure")),
            ]),
            ("vof.gasSpace.vent.mode", vec![
                (G4H, closes(json!({ "vent": { "setPressure": 110000, "mode": "hold" } }), true), Moves("closed", "vent")),
                (G4H, closes(json!({ "vent": { "setPressure": 110000, "mode": "cycle" } }), true), Refused("vof.gasSpace.vent.mode")),
            ]),
            ("vof.sigma", vec![
                (G1, vec![("/vof/sigma", json!(0.5))], Moves("props", "sigma")),
                (G1, vec![("/vof/sigma", json!(-1))], Refused("vof.sigma")),
            ]),
            ("vof.alpha.cAlpha", one(G1, "/vof/alpha/cAlpha", json!(0.5), Moves("props", "c_alpha"))),
            ("vof.alpha.nAlphaSubCycles", vec![
                (G1, vec![("/vof/alpha/nAlphaSubCycles", json!(3))], Moves("controls", "n_alpha_sub_cycles")),
                (G1, vec![("/vof/alpha/nAlphaSubCycles", json!(0))], Refused("vof.alpha.nAlphaSubCycles")),
            ]),
            ("vof.alpha.nAlphaLimiterIters", one(G1, "/vof/alpha/nAlphaLimiterIters", json!(1), Moves("controls", "n_limiter_iters"))),
            ("vof.alpha.maxAlphaCo", one(G1, "/vof/alpha/maxAlphaCo", json!(0.2), Moves("controls", "max_alpha_co"))),
            ("vof.alpha.maxAlphaSubCycles", one(G1, "/vof/alpha/maxAlphaSubCycles", json!(20), Moves("controls", "max_sub_cycles"))),
            ("vof.interfaceGravity", vec![
                (G1, vec![("/vof/interfaceGravity", json!("sharp"))], Moves("controls", "interface_gravity")),
                (G1, vec![("/vof/interfaceGravity", json!("mixture"))], Same),
                (G1, vec![("/vof/interfaceGravity", json!("smooth"))], Noted("controls")),
            ]),
            ("vof.marangoni.dSigmaDT", vec![
                (G3, vec![("/vof/marangoni/dSigmaDT", json!(-1e-4))], Moves("thermal", "dsigma_dt")),
                (G1, vec![("/vof/marangoni", json!({ "dSigmaDT": -1e-4, "T0": 300 }))], Noted("thermal")),
            ]),
            ("vof.marangoni.T0", one(G3, "/vof/marangoni/T0", json!(330), Moves("thermal", "t0"))),
            ("vof.marangoni.sigmaMin", one(G3, "/vof/marangoni/sigmaMin", json!(0.01), Moves("thermal", "sigma_min"))),
            ("vof.phaseChange.model", vec![
                (G4c, vec![("/vof/phaseChange/model", json!("Kunz"))], Moves("phase_change", "")),
                (G4c, vec![("/initial/T", json!(300)), ("/vof/phases/0/cp", json!(1)), ("/vof/phases/0/kappa", json!(1)), ("/vof/phases/1/cp", json!(1)), ("/vof/phases/1/kappa", json!(1))], Refused("vof.phaseChange")),
                (G4c, vec![("/numerics/ddt", json!("backward"))], Refused("vof.phaseChange")),
            ]),
            ("vof.phaseChange.pSat", one(G4c, "/vof/phaseChange/pSat", json!(2000), Moves("phase_change", "p_sat"))),
            ("vof.phaseChange.UInf", vec![
                (G4c, vec![("/vof/phaseChange/UInf", json!(2))], Moves("phase_change", "u_inf")),
                (G4c, vec![("/vof/phaseChange/UInf", json!(0))], Refused("vof.phaseChange (model Merkle)")),
            ]),
            ("vof.phaseChange.tInf", one(G4c, "/vof/phaseChange/tInf", json!(0.002), Moves("phase_change", "t_inf"))),
            ("vof.phaseChange.Cc", one(G4c, "/vof/phaseChange/Cc", json!(1e-6), Moves("phase_change", "c_c"))),
            ("vof.phaseChange.Cv", one(G4c, "/vof/phaseChange/Cv", json!(1e-10), Moves("phase_change", "c_v"))),
            ("vof.phaseChange.n", one(G1, "/vof/phaseChange", json!({ "model": "SchnerrSauer", "pSat": 1000, "n": 1e9 }), Moves("phase_change", ""))),
            ("vof.phaseChange.TSat", one(G4L, "/vof/phaseChange/TSat", json!(360), Moves("phase_change", "t_sat"))),
            ("vof.phaseChange.latentHeat", one(G4L, "/vof/phaseChange/latentHeat", json!(2e5), Moves("phase_change", "latent_heat"))),
            ("vof.phaseChange.rEvap", one(G4L, "/vof/phaseChange/rEvap", json!(2e-4), Moves("phase_change", "r_evap"))),
            ("vof.phaseChange.rCond", one(G4L, "/vof/phaseChange/rCond", json!(2e-4), Moves("phase_change", "r_cond"))),
            ("vof.phaseChange.kinetics", vec![
                (G4H, vec![("/vof/phaseChange", json!({ "model": "InterfaceHeat", "TSat": 350, "latentHeat": 3e6 }))], Moves("phase_change", "kinetics")),
                (G4H, vec![("/vof/phaseChange", json!({ "model": "InterfaceHeat", "TSat": 350, "latentHeat": 3e6, "kinetics": "Hertz" }))],
                    NotedAs("phase_change", "Some(InterfaceHeat { t_sat: 350.0, latent_heat: 3000000.0, kinetics: Equilibrium, layer: Resolved })")),
                (G4H, vec![("/vof/phaseChange/kinetics", json!("Tanasawa"))], Refused("vof.phaseChange.pRef")),
                (G1, vec![("/vof/phaseChange", json!({ "model": "InterfaceHeat", "TSat": 350, "latentHeat": 3e6 }))], Refused("vof.phaseChange (model InterfaceHeat)")),
            ]),
            ("vof.phaseChange.layer", vec![
                (G4H, vec![("/vof/phaseChange/layer", json!("age"))], Moves("phase_change", "layer")),
                (G4H, vec![("/vof/phaseChange", json!({ "model": "InterfaceHeat", "TSat": 350, "latentHeat": 3e6, "layer": "thin" }))],
                    NotedAs("phase_change", "Some(InterfaceHeat { t_sat: 350.0, latent_heat: 3000000.0, kinetics: Equilibrium, layer: Resolved })")),
            ]),
            ("vof.phaseChange.initialAge", vec![
                (G4H, vec![("/vof/phaseChange/layer", json!("age")), ("/vof/phaseChange/initialAge", json!(5))], Moves("phase_change", "layer")),
                (G4H, vec![("/vof/phaseChange/initialAge", json!(5))], Refused("vof.phaseChange.initialAge")),
                (G4H, vec![("/vof/phaseChange/layer", json!("age")), ("/vof/phaseChange/initialAge", json!(-1))], Refused("InterfaceHeatCoeffs/initialAge")),
            ]),
            ("vof.phaseChange.strain", vec![
                (G4H, vec![("/vof/phaseChange/layer", json!("age")), ("/vof/phaseChange/strain", json!("resolved"))], Moves("phase_change", "layer")),
                (G4H, vec![("/vof/phaseChange/strain", json!("resolved"))], Refused("vof.phaseChange.strain")),
                (G4H, vec![("/vof/phaseChange", json!({ "model": "InterfaceHeat", "TSat": 350, "latentHeat": 3e6, "layer": "age", "strain": "cells" }))],
                    NotedAs("phase_change", "Some(InterfaceHeat { t_sat: 350.0, latent_heat: 3000000.0, kinetics: Equilibrium, layer: Age { initial: 0.0, strain: None, renewal: None } })")),
            ]),
            ("vof.phaseChange.renewal", vec![
                (G4H, vec![("/vof/phaseChange/layer", json!("age")), ("/vof/phaseChange/renewal", json!("none"))], Moves("phase_change", "layer")),
                (G4H, vec![("/vof/phaseChange/renewal", json!("breaking"))], Refused("vof.phaseChange.renewal")),
                (G4H, vec![("/vof/phaseChange", json!({ "model": "InterfaceHeat", "TSat": 350, "latentHeat": 3e6, "layer": "age", "renewal": "waves" }))],
                    NotedAs("phase_change", "Some(InterfaceHeat { t_sat: 350.0, latent_heat: 3000000.0, kinetics: Equilibrium, layer: Age { initial: 0.0, strain: None, renewal: None } })")),
            ]),
            ("vof.phaseChange.sigma", vec![
                (G4H, vec![("/vof/phaseChange/sigma", json!(0.4))], Moves("phase_change", "sigma")),
                (G4H, vec![("/vof/phaseChange/sigma", json!(1.5))], Refused("vof.phaseChange (model InterfaceHeat)")),
                (G4H, vec![("/vof/phaseChange/sigma", Value::Null)], Refused("vof.phaseChange.sigma")),
            ]),
            ("vof.phaseChange.molarMass", vec![
                (G4H, vec![("/vof/phaseChange/molarMass", json!(0.028))], Moves("phase_change", "molar_mass")),
                (G4H, vec![("/vof/phaseChange/molarMass", json!(28))], Refused("InterfaceHeatCoeffs/molarMass")),
            ]),
            ("vof.phaseChange.pRef", one(G4H, "/vof/phaseChange/pRef", json!(2e5), Moves("phase_change", "p_ref"))),
            ("vof.motion.centre", vec![
                (G8, vec![("/vof/motion/centre", json!([0, 0, 0]))], Moves("motion", "centre")),
                (G8, vec![("/vof/motion/centre", Value::Null)], Refused("vof.motion.centre")),
            ]),
            ("vof.motion.rampTime", one(G8, "/vof/motion/rampTime", json!(0.5), Moves("motion", "ramp_time"))),
            ("vof.motion.translation", one(G8, "/vof/motion/translation/x/0/amplitude", json!(0.0002), Moves("motion", "dofs"))),
            ("vof.motion.rotation", one(G8, "/vof/motion/rotation/z/1/period", json!(0.05), Moves("motion", "dofs"))),
            ("vof.motion.table", vec![
                (G1, vec![("/vof/motion", json!({ "centre": [0, 0, 0], "table": "motion.csv" }))], Moves("motion", "")),
                (G8, vec![("/vof/motion/table", json!("motion.csv"))], Refused("vof.motion.table")),
            ]),
            ("turbulence.kind", one(G2, "/turbulence/kind", json!("LES"), NotedAs("ras", "None"))),
            ("turbulence.model", vec![
                (G2, vec![("/turbulence", sst())], Moves("ras", "selection")),
                (G2, vec![("/turbulence/model", json!("kOmega"))], NotedAs("ras", "None")),
            ]),
            ("turbulence.wallFunctions.kappa", one(G2, "/turbulence/wallFunctions/kappa", json!(0.4), Moves("ras", "kappa"))),
            ("turbulence.wallFunctions.E", one(G2, "/turbulence/wallFunctions/E", json!(9), Moves("ras", "e"))),
            ("turbulence.wallTreatment", vec![
                (G2, vec![("/turbulence/wallTreatment", json!("spalding")), ("/patches/3/nut", Value::Null)], Moves("turb", "")),
            ]),
            ("turbulence.coeffs", vec![
                (G2, vec![("/turbulence/coeffs", json!({ "C1": 1.5 }))], Moves("ras", "c1")),
                (G2, vec![("/turbulence/coeffs", json!({ "Cmu": 0.1 }))], Moves("ras", "cmu")),
            ]),
            ("patches[].match", one(G1, "/patches/2/match", json!("nothing"), Same)),
            ("patches[].kind", vec![
                (G1, vec![("/patches/2/kind", json!("open"))], Moves("alpha", "")),
                (G1, vec![("/patches/2/kind", json!("farfield"))], Refused("patches[\"leftWall\"].kind")),
            ]),
            ("patches[].U", one(G1, "/patches/2/U", bc("fixedValue", json!([0, 0.1, 0])), Moves("U", ""))),
            ("patches[].p", one(G1, "/patches/1/p", bc("fixedValue", json!(100)), Moves("p_rgh", ""))),
            ("patches[].T", vec![
                (G3, vec![("/patches/2/T", bc("fixedValue", json!(500)))], Moves("T", "")),
                (G1, vec![("/patches/2/T", bc("fixedValue", json!(500)))], Refused("patches[\"leftWall\"].T")),
            ]),
            ("patches[].alpha", one(G1, "/patches/2/alpha", bc("fixedValue", json!(1)), Moves("alpha", ""))),
            ("patches[].k", vec![
                (G2, vec![("/patches/1/k", bc("fixedValue", json!(1e-3)))], Moves("turb", "")),
                (G1, vec![("/patches/1/k", bc("fixedValue", json!(1e-3)))], Refused("patches[\"atmosphere\"].k")),
            ]),
            ("patches[].epsilon", vec![
                (G2, vec![("/patches/1/epsilon", bc("fixedValue", json!(1e-3)))], Moves("turb", "")),
                (G2w, vec![("/patches/1/epsilon", bc("fixedValue", json!(1e-3)))], Refused("patches[\"atmosphere\"].epsilon")),
            ]),
            ("patches[].omega", vec![
                (G2w, vec![("/patches/1/omega", bc("fixedValue", json!(2)))], Moves("turb", "")),
                (G2, vec![("/patches/1/omega", bc("fixedValue", json!(2)))], Refused("patches[\"atmosphere\"].omega")),
            ]),
            ("patches[].nut", one(G2, "/patches/1/nut", bc("calculated", json!(1e-6)), Moves("turb", ""))),
            ("patches[].treatment", vec![
                (G2, vec![("/patches/3/treatment", json!("spalding")), ("/patches/3/nut", Value::Null)], Moves("turb", "")),
                (G1, vec![("/patches/3/treatment", json!("spalding"))], Refused("patches[\".*\"].treatment")),
            ]),
            ("patches[].Ks", vec![
                (G2, vec![("/patches/3/treatment", json!("rough")), ("/patches/3/Ks", json!(1e-3)), ("/patches/3/nut", Value::Null)], Moves("turb", "")),
                (G2, vec![("/patches/3/Ks", json!(1e-3))], Refused("patches[\".*\"].Ks")),
            ]),
            ("patches[].Cs", vec![
                (G2, vec![("/patches/3/treatment", json!("rough")), ("/patches/3/Ks", json!(1e-3)), ("/patches/3/Cs", json!(0.7)), ("/patches/3/nut", Value::Null)], Moves("turb", "")),
                (G1, vec![("/patches/3/Cs", json!(0.7))], Refused("patches[\".*\"].Cs")),
            ]),
            ("patches[].nuTilda", one(G2, "/patches/1/nuTilda", bc("fixedValue", json!(0)), Refused("patches[\"atmosphere\"].nuTilda"))),
            ("patches[].gamma", one(G2, "/patches/1/gamma", bc("fixedValue", json!(0)), Refused("patches[\"atmosphere\"].gamma"))),
            ("patches[].ReThetat", one(G2, "/patches/1/ReThetat", bc("fixedValue", json!(0)), Refused("patches[\"atmosphere\"].ReThetat"))),
            ("patches[].turbulence", one(G2, "/patches/1/turbulence", json!({ "intensity": 0.05, "mixingLength": 0.01 }), Refused("patches[\"atmosphere\"].turbulence"))),
            ("patches[].freestream", one(G1, "/patches/1/freestream", json!({ "U": [0, 0, 0], "p": 0, "T": 300 }), Refused("patches[\"atmosphere\"].freestream"))),
            ("initial.U", one(G1, "/initial/U", json!([0.1, 0, 0]), Moves("U", ""))),
            ("initial.p", one(G1, "/initial/p", json!(10), Moves("p_rgh", ""))),
            ("initial.alpha", one(G1, "/initial/alpha", json!(0.5), Moves("alpha", ""))),
            ("initial.T", vec![
                (G3, vec![("/initial/T", json!(310))], Moves("T", "")),
                (G4L, vec![("/initial/T", Value::Null), ("/patches/2/T", Value::Null), ("/patches/3/T", Value::Null), ("/numerics/div/div(rhoPhi,T)", Value::Null)], Refused("initial.T")),
            ]),
            ("initial.k", vec![
                (G2, vec![("/initial/k", json!(2e-4))], Moves("turb", "")),
                (G1, vec![("/initial/k", json!(2e-4))], Refused("initial.k")),
                (G2, vec![("/initial/k", Value::Null)], Refused("initial.k")),
            ]),
            ("initial.epsilon", vec![
                (G2, vec![("/initial/epsilon", json!(2e-5))], Moves("turb", "")),
                (G2w, vec![("/initial/epsilon", json!(2e-5))], Refused("initial.epsilon")),
            ]),
            ("initial.omega", vec![
                (G2w, vec![("/initial/omega", json!(3))], Moves("turb", "")),
                (G1, vec![("/initial/omega", json!(3))], Refused("initial.omega")),
            ]),
            ("initial.nut", one(G2, "/initial/nut", json!(1e-6), Moves("turb", ""))),
            ("initial.nuTilda", one(G2, "/initial/nuTilda", json!(1e-6), Refused("initial.nuTilda"))),
            ("initial.gamma", one(G2, "/initial/gamma", json!(1), Refused("initial.gamma"))),
            ("initial.ReThetat", one(G2, "/initial/ReThetat", json!(100), Refused("initial.ReThetat"))),
            ("initial.regions[].box", one(G1, "/initial/regions/0/box/max", json!([0.1, 0.1, 1]), Moves("alpha", ""))),
            ("initial.regions[].U", one(G1, "/initial/regions/0", region("U", json!([0.1, 0, 0])), Moves("U", ""))),
            ("initial.regions[].p", one(G1, "/initial/regions/0", region("p", json!(5)), Moves("p_rgh", ""))),
            ("initial.regions[].T", one(G3, "/initial/regions/0", region("T", json!(350)), Moves("T", ""))),
            ("initial.regions[].alpha", vec![
                (G1, vec![("/initial/regions/0/alpha", json!(0.5))], Moves("alpha", "")),
                (G1, vec![("/initial/regions/0/alpha", json!(1.5))], Refused("initial.regions[0].alpha")),
            ]),
            ("numerics.algorithm.kind", vec![
                (G1, vec![("/numerics/algorithm/kind", json!("PISO"))], Same),
                (G1, vec![("/numerics/algorithm/kind", json!("SIMPLE"))], Refused("numerics.algorithm.kind")),
            ]),
            ("numerics.algorithm.correctors", vec![
                (G1, vec![("/numerics/algorithm/correctors", json!(3))], Moves("controls", "n_correctors")),
                (G1, vec![("/numerics/algorithm/correctors", json!(0))], Refused("numerics.algorithm.correctors")),
            ]),
            ("numerics.algorithm.outerCorrectors", vec![
                (G1, vec![("/numerics/algorithm/outerCorrectors", json!(3))], Moves("controls", "n_outer_correctors")),
                (G1, vec![("/numerics/algorithm/outerCorrectors", json!(0))], Refused("numerics.algorithm.outerCorrectors")),
                (G1, vec![("/numerics/algorithm/outerCorrectors", json!(1025))], Refused("numerics.algorithm.outerCorrectors")),
            ]),
            ("numerics.ddt", vec![
                (G1, vec![("/numerics/ddt", json!("backward"))], Moves("controls", "ddt")),
                (G1, vec![("/numerics/ddt", json!("CrankNicolson 0.9"))], Noted("controls")),
                (G1, vec![("/numerics/ddt", json!("steadyState"))], Noted("controls")),
                (G1, vec![("/numerics/ddt", json!("CoEuler"))], Noted("controls")),
            ]),
            ("numerics.div.default", vec![
                (G1, vec![("/numerics/div", json!({ "default": "Gauss linear" }))], Moves("controls", "div_scheme")),
                (G1, vec![("/numerics/div/default", json!("Gauss linear"))], Same),
            ]),
            ("numerics.div.div(rhoPhi,U)", vec![
                (G1, vec![("/numerics/div/div(rhoPhi,U)", json!("Gauss linear"))], Moves("controls", "div_scheme")),
                (G1, vec![("/numerics/div", json!({ "default": "Gauss upwind", "div(phi,U)": "Gauss linear" }))], Moves("controls", "div_scheme")),
                (G1, vec![("/numerics/div/div(rhoPhi,U)", json!("bounded Gauss linearUpwind grad(U)"))], Noted("controls")),
                (G1, vec![("/numerics/div/div(phi,U)", json!("Gauss linear"))], Refused("numerics.div.div(phi,U)")),
            ]),
            ("numerics.div.div(phi,alpha), div(phirb,alpha)", vec![
                (G1, vec![("/numerics/div/div(phi,alpha.water)", json!("Gauss linear")), ("/numerics/div/div(phirb,alpha)", json!("Gauss linear"))], Same),
                (G1, vec![("/numerics/div/div(phi,alpha)", json!("Gauss vanLeer"))], Noted("controls")),
                (G1, vec![("/numerics/div/div(phirb,alpha.water)", json!("Gauss vanLeer"))], Noted("controls")),
            ]),
            ("numerics.div.div(rhoPhi,T)", vec![
                (G3, vec![("/numerics/div/div(rhoPhi,T)", json!("Gauss linear"))], Moves("thermal", "div_scheme")),
                (G3, vec![("/numerics/div/div(rhoPhi,T)", json!("bounded Gauss upwind"))], Noted("thermal")),
                (G1, vec![("/numerics/div/div(rhoPhi,T)", json!("Gauss linear"))], Refused("numerics.div.div(rhoPhi,T)")),
            ]),
            ("numerics.div.div(phi,k), div(phi,epsilon|omega)", vec![
                (G2, vec![("/numerics/div/div(phi,k)", json!("Gauss linear"))], Moves("ras", "div_scheme")),
                (G2w, vec![("/numerics/div/div(phi,omega)", json!("Gauss linear"))], Moves("ras", "eps_div_scheme")),
                (G2, vec![("/numerics/div/div(phi,omega)", json!("Gauss linear"))], Refused("numerics.div.div(phi,omega)")),
            ]),
            ("numerics.div.<other>", one(G1, "/numerics/div/div(phi,Y)", json!("Gauss linear"), Refused("numerics.div.div(phi,Y)"))),
            ("numerics.grad", vec![
                (G1, vec![("/numerics/grad", json!("leastSquares"))], Moves("controls", "grad_u")),
                (G1, vec![("/numerics/grad", json!("leastSquares"))], Moves("controls", "grad_p")),
                (G1, vec![("/numerics/grad", json!("leastSquares"))], Moves("controls", "grad_alpha")),
                (G3, vec![("/numerics/grad", json!("leastSquares"))], Moves("thermal", "grad_t")),
            ]),
            ("numerics.laplacian.snGrad", vec![
                (G1, vec![("/numerics/laplacian/snGrad", json!("corrected"))], Moves("controls", "sn_grad")),
                (G3, vec![("/numerics/laplacian/snGrad", json!("corrected"))], Moves("thermal", "sn_grad")),
            ]),
            ("numerics.laplacian.nonOrthogonalCorrectors", one(G1, "/numerics/laplacian/nonOrthogonalCorrectors", json!(1), Moves("controls", "n_non_orth_correctors"))),
            ("numerics.relaxation.U", vec![
                (G1, vec![("/numerics/relaxation/U", json!(0.4))], Moves("controls", "u_relax")),
                (G1, vec![("/numerics/relaxation/U", json!(0))], Refused("numerics.relaxation.U")),
            ]),
            ("numerics.relaxation.T", vec![
                (G3, vec![("/numerics/relaxation/T", json!(1))], Same),
                (G3, vec![("/numerics/relaxation/T", json!(0.9))], Noted("thermal")),
            ]),
            ("numerics.relaxation.k, epsilon|omega", vec![
                (G2, vec![("/numerics/relaxation/k", json!(0.7))], Moves("ras", "k_relax")),
                (G2w, vec![("/numerics/relaxation/omega", json!(0.7))], Moves("ras", "eps_relax")),
                (G1, vec![("/numerics/relaxation/k", json!(0.7))], Refused("numerics.relaxation.k")),
            ]),
            ("numerics.relaxation.p_rgh", one(G1, "/numerics/relaxation/p_rgh", json!(0.7), Noted("controls"))),
            ("numerics.relaxation.<other>", one(G1, "/numerics/relaxation/p", json!(0.7), Refused("numerics.relaxation.p"))),
            ("numerics.solvers[] (p_rgh)", vec![
                (G1, vec![("/numerics/solvers/0/tolerance", json!(1e-6))], Moves("controls", "p_solver")),
                (G1, vec![("/numerics/solvers/0", rule("p_rgh", "GAMG", "diagonal"))], Moves("controls", "p_solver")),
                (G1, vec![("/numerics/solvers/0", rule("p_rgh", "PCG", "cartesianMG"))], Moves("controls", "p_solver")),
                (G1, vec![("/numerics/solvers/0/match", json!("p"))], Refused("numerics.solvers[\"p\"]")),
            ]),
            ("numerics.solvers[].gamg", one(G5, "/numerics/solvers/0/gamg", json!({ "nPreSweeps": 1 }), Moves("controls", "p_solver"))),
            ("numerics.solvers[] (U)", vec![
                (G1, vec![("/numerics/solvers/1/maxIter", json!(77))], Moves("controls", "u_solver")),
                (G1, vec![("/numerics/solvers/1/solver", json!("GAMG"))], Noted("controls")),
                (G1, vec![("/numerics/solvers/1/preconditioner", json!("GAMG"))], Noted("controls")),
            ]),
            ("numerics.solvers[] (T)", vec![
                (G3, vec![("/numerics/solvers/-", rule("T", "PCG", "DIC"))], Moves("thermal", "t_solver")),
                (G3, vec![("/numerics/solvers/-", rule("T", "GAMG", "DIC"))], Refused("numerics.solvers[\"T\"]")),
                (G1, vec![("/numerics/solvers/-", rule("T", "PCG", "DIC"))], Refused("numerics.solvers[\"T\"]")),
            ]),
            ("numerics.solvers[] (k, epsilon|omega)", vec![
                (G2, vec![("/numerics/solvers/2/tolerance", json!(1e-5))], Moves("ras", "k_solver")),
                (G2, vec![("/numerics/solvers/2/tolerance", json!(1e-5))], Moves("ras", "epsilon_solver")),
            ]),
            ("run.endTime", vec![
                (G1, vec![("/run/endTime", json!(0.002))], Moves("run", "end_time")),
                (G1, vec![("/run/endTime", json!(0))], Refused("run.endTime")),
            ]),
            ("run.deltaT", vec![
                (G1, vec![("/run/deltaT", json!(0.001))], Moves("controls", "delta_t")),
                (G1, vec![("/run/deltaT", json!(0))], Refused("run.deltaT")),
            ]),
            ("run.adjustTimeStep", vec![
                (G1, vec![("/run/adjustTimeStep", json!(true))], Moves("controls", "adjust_time_step")),
                (G2, vec![("/run/adjustTimeStep", json!(true))], Moves("controls", "adjust_time_step")),
            ]),
            ("run.maxCo", one(G1b, "/run/maxCo", json!(0.02), Moves("controls", "max_co"))),
            ("run.maxDeltaT", one(G1b, "/run/maxDeltaT", json!(0.0006), Moves("controls", "max_delta_t"))),
            ("output", one(G1, "/output", json!({ "exact": { "format": "vtu" } }), Refused("output"))),
            ("sources", one(G1, "/sources", json!([{ "type": "momentumSource", "field": "U", "bodyForce": [1, 0, 0] }]), Refused("sources"))),
            ("motion", one(G1, "/motion", json!({ "patches": [] }), Elsewhere("T-J11"))),
            ("parcels", one(G1, "/parcels", json!({ "capacity": 10, "injectors": [] }), Refused("parcels"))),
            ("species", one(G1, "/species", json!({ "names": ["O2", "N2"] }), Refused("species"))),
            ("chemistry", one(G1, "/chemistry", json!({ "mechanism": "a.ck", "thermo": "b.dat" }), Refused("chemistry"))),
            ("combustion", one(G1, "/combustion", json!({ "model": "laminar" }), Refused("combustion"))),
            ("radiation", one(G1, "/radiation", json!({ "model": "P1" }), Refused("radiation"))),
            ("dust", one(G1, "/dust", json!({ "thermo": "formula", "phi": 0.62 }), Refused("dust"))),
            ("vent", one(G1, "/vent", json!({ "normal": [1, 0, 0], "pStat": 5000 }), Refused("vent"))),
        ]
    }

    /// The first column of SPEC-LIT 20.12's key table.
    fn keys_of_the_spec() -> Vec<String> {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("SPEC-LIT.md");
        let text = std::fs::read_to_string(&p).expect("SPEC-LIT.md");
        let sec = text.split("\n### 20.12 ").nth(1).expect("SPEC-LIT has no section 20.12");
        let sec = sec.split("\n### ").next().unwrap_or("").split("\n## ").next().unwrap_or("");
        sec.lines()
            .skip_while(|l| !l.starts_with("| JSONC key |"))
            .skip(2)
            .take_while(|l| l.starts_with("| "))
            .map(|l| l.split('`').nth(1).expect("a key in backticks").replace("\\|", "|"))
            .collect()
    }

    /// L-J2 (D and refusals): every key of the table is honoured, accepted
    /// with one meaning, or refused by name.
    #[test]
    fn every_vof_json_key_is_honoured_or_refused_by_name() {
        let _g = permissive_test_guard();
        set_permissive(false);
        let table = key_table();
        let mut checks = 0;
        let mut wrong = Vec::new();
        for (key, rows) in &table {
            for (n, (g, edits, then)) in rows.iter().enumerate() {
                checks += 1;
                let base = json_text(*g);
                let text = with(&base, edits);
                let what = format!("{key} (check {n}, {g:?})");
                let got = snapshot(&text);
                let refusal = |k: &str| match &got {
                    Ok(_) => Some(format!("{what}: accepted")),
                    Err(e) => {
                        let e = e.to_string();
                        // `config`'s own texts carry no double space.
                        // The motion's keys are refused by its own section.
                        let section = match k {
                            "vof.fluid" | "vof.pressure" => "20.20",
                            k if k.starts_with("vof.motion") => "20.14",
                            k if k.starts_with("vof.") && ["beta", "buoyancy", "gasSpace"].iter().any(|w| k.contains(w)) => "20.21",
                            _ => SECTION,
                        };
                        let bad = !e.contains(k) || !e.contains(section);
                        bad.then(|| format!("{what}: does not name {k} and {section}: {e}"))
                    }
                };
                let base = snapshot(&base).unwrap_or_else(|e| panic!("{g:?}: {e}"));
                let fault = match then {
                    Moves(entry, field) => match &got {
                        Err(e) => Some(format!("{what}: refused: {e}")),
                        Ok(s) => (field_of(&s[entry], field) == field_of(&base[entry], field))
                            .then(|| format!("{what}: {entry}.{field} did not move")),
                    },
                    Same => match &got {
                        Err(e) => Some(format!("{what}: refused: {e}")),
                        Ok(s) => (*s != base).then(|| format!("{what}: the run changed")),
                    },
                    Refused(k) => refusal(k),
                    Noted(entry) | NotedAs(entry, _) => {
                        let root = key.split(['[', ',', ' ', '<']).next().unwrap_or(key);
                        refusal(root).or_else(|| {
                            reset_warnings();
                            set_permissive(true);
                            let p = snapshot(&text);
                            set_permissive(false);
                            let want = if let NotedAs(_, w) = then { w } else { base[entry].as_str() };
                            match p {
                                Err(e) => Some(format!("{what}: refused under -permissive: {e}")),
                                Ok(s) => (s[entry] != want)
                                    .then(|| format!("{what}: -permissive gives {entry} = {}", s[entry])),
                            }
                        })
                    }
                    Elsewhere(test) => {
                        println!("  {key}: refused by the driver ({test})");
                        None
                    }
                };
                wrong.extend(fault);
            }
        }
        assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
        let keys: Vec<String> = table.iter().map(|(k, _)| k.to_string()).collect();
        assert_eq!(keys, keys_of_the_spec(), "the test's rows are not SPEC-LIT 20.12's");
        println!("[20.12] L-J2 {} keys, {checks} checks", keys.len());
    }

    /// L-J3 (D): the alpha field by preset, its regions, and the fraction's
    /// refusals.
    #[test]
    fn the_alpha_field_and_the_regions_lower_by_preset() {
        let _g = permissive_test_guard();
        set_permissive(false);
        let alpha_of = |edits: &[(&str, Value)]| {
            lower_text(&with(&base_json(), edits)).map(|l| l.alpha_field.expect("a vof case has alpha").boundary)
        };
        let b = alpha_of(&[]).expect("the base lowers");
        assert_eq!(b["leftWall"].type_name, "zeroGradient");
        assert_eq!(b["atmosphere"].type_name, "inletOutlet");
        assert_eq!((&b["atmosphere"].inlet_value[..], &b["atmosphere"].value[..]), (&[0.0][..], &[0.0][..]));
        assert_eq!(b["back"].type_name, "empty");
        let b = alpha_of(&[("/patches/2/kind", json!("symmetry")), ("/patches/2/match", json!("leftWall"))])
            .expect("a symmetry side lowers");
        assert_ne!(b["leftWall"].type_name, "zeroGradient");
        let inlet = [
            ("/patches/2/kind", json!("inlet")),
            ("/patches/2/U", json!({ "type": "fixedValue", "value": [0.1, 0, 0] })),
        ];
        let e = alpha_of(&inlet).err().expect("an inlet without alpha").to_string();
        assert!(e.contains("patches[\"leftWall\"].alpha") && e.contains(SECTION), "{e}");
        let mut full = inlet.to_vec();
        full.push(("/patches/2/alpha", json!({ "type": "fixedValue", "value": 1 })));
        assert_eq!(alpha_of(&full).expect("an inlet with alpha")["leftWall"].value, vec![1.0]);
        for kind in ["farfield", "supersonicInlet"] {
            let e = alpha_of(&[("/patches/2/kind", json!(kind))]).err().expect(kind).to_string();
            assert!(e.contains("patches[\"leftWall\"]") && e.contains(SECTION), "{e}");
        }
        let e = alpha_of(&[("/patches/2/alpha", json!({ "type": "fixedFluxTemperature", "q": 1 }))]).err();
        assert!(e.expect("a heat flux on alpha").to_string().contains("patches[\"leftWall\"].alpha"));

        // The G1 column: 4 x 20 cells, the cells whose centre is in the box.
        let l = lower_text(&base_json()).expect("the base lowers");
        let hm = build_host_mesh(&vof_raw_mesh(&l).expect("mesh")).expect("host mesh");
        let f = vof_fields(&l, &hm).expect("fields");
        assert_eq!(f.region_cells, vec![80]);
        for c in 0..hm.n_cells {
            let inside = hm.c[c].x < 0.05 && hm.c[c].y < 0.1;
            assert_eq!(f.alpha.internal[c], if inside { 1.0 } else { 0.0 }, "cell {c}");
        }

        for (edits, key) in [
            (vec![("/initial/regions/0/alpha", json!(1.5))], "initial.regions[0].alpha"),
            (vec![("/initial/alpha", json!(-0.1))], "initial.alpha"),
            (vec![("/initial/alpha", Value::Null)], "initial.alpha"),
            (vec![("/patches/2/alpha", json!({ "type": "fixedValue", "value": 1.5 }))], "patches[\"leftWall\"].alpha"),
            (vec![("/patches/2/alpha", json!({ "type": "inletOutlet", "inletValue": -0.1 }))], "patches[\"leftWall\"].alpha"),
            (
                vec![("/patches/2/alpha", json!({ "type": "fixedProfile", "direction": [0, 1, 0], "profile": [[0, 1], [0.1, 2]] }))],
                "patches[\"leftWall\"].alpha",
            ),
        ] {
            let e = lower_text(&with(&base_json(), &edits)).err().expect(key).to_string();
            assert!(e.contains(key) && e.contains(SECTION), "{e}");
        }
        // Without the block, each alpha key is refused by the lowering itself.
        let bare = [("/vof", Value::Null), ("/initial/alpha", Value::Null), ("/initial/regions", Value::Null)];
        let lower_bare = |more: (&'static str, Value)| {
            let mut e = bare.to_vec();
            e.push(more);
            read_case_jsonc_str(&with(&base_json(), &e), "bare").and_then(|c| c.lower())
        };
        assert!(lower_bare(("/name", json!("bare"))).is_ok(), "the base without its vof block lowers");
        for (more, key) in [
            (("/initial/alpha", json!(0)), "initial.alpha"),
            (("/patches/2/alpha", json!({ "type": "zeroGradient" })), "patches[\"leftWall\"].alpha"),
            (
                ("/initial/regions", json!([{ "box": { "min": [0, 0, 0], "max": [1, 1, 1] }, "alpha": 1 }])),
                "initial.regions[0].alpha",
            ),
        ] {
            let e = lower_bare(more).err().expect(key).to_string();
            assert!(e.contains(key) && e.contains(SECTION), "{e}");
        }
        println!("[20.12] L-J3 80 cells in the column");
    }

    fn cases_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../cases")
    }

    /// L-J4 (D): a shipped case without the new keys lowers without them, and
    /// the block added to one is refused by every other driver.
    #[test]
    fn a_case_without_the_new_keys_lowers_exactly_as_before() {
        let _g = permissive_test_guard();
        set_permissive(false);
        let mut n = 0;
        for e in std::fs::read_dir(cases_dir()).expect("cases/") {
            let p = e.expect("dir entry").path();
            let name = p.file_name().unwrap_or_default().to_string_lossy().into_owned();
            if !name.ends_with(".jsonc")
                || name.ends_with(".cht.jsonc")
                || name.ends_with(".dc.jsonc")
                || name == "damBreak.jsonc"
                || name == "closedNitrogenTank.jsonc"
                || name == "nitrogenTankAccurate.jsonc"
                || name == "sloshingTank.jsonc"
            {
                continue;
            }
            let l = crate::io::case_json::read_case_jsonc(&p).and_then(|c| c.lower());
            let l = l.unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(l.vof.is_none() && l.alpha_field.is_none() && l.run.max_delta_t.is_none(), "{name}");
            assert!(l.refuse_vof().is_ok(), "{name}");
            n += 1;
        }
        assert!(n >= 4, "only {n} shipped cases read");
        let p = cases_dir().join("plume.jsonc");
        let mut c = crate::io::case_json::read_case_jsonc(&p).expect("plume");
        c.vof = read_case_jsonc_str(&with(&base_json(), &[]), "base").expect("base").vof;
        // plume.jsonc has initial.T, so the phases state cp and kappa.
        for ph in &mut c.vof.as_mut().expect("the block").phases {
            (ph.cp, ph.kappa) = (Some(1.0), Some(1.0));
        }
        c.initial.alpha = Some(0.0);
        for r in &mut c.patches {
            if r.kind == PatchPresetKind::Inlet {
                r.alpha = Some(crate::io::case_json::ScalarBc::FixedValue { value: 0.0 });
            }
        }
        let e = c.lower().expect("plume with a vof block lowers").refuse_vof().err().expect("refused").to_string();
        assert!(e.contains("vof") && e.contains("ofgpu-vof") && e.contains(SECTION), "{e}");
        println!("[20.12] L-J4 {n} shipped cases");
    }

    /// L-J6 (D): the shipped damBreak lowers strictly, every constructor
    /// takes it, and its two phases are the generator's.
    #[test]
    fn the_shipped_dam_break_lowers_and_builds() {
        let _g = permissive_test_guard();
        set_permissive(false);
        let case = crate::io::case_json::read_case_jsonc(&cases_dir().join("damBreak.jsonc")).expect("reads");
        let l = lower_for_vof(&case).expect("lowers");
        let props = vof_properties(&l).expect("properties");
        let ctrl = vof_controls(&l).expect("controls");
        let dir = scratch("shipped");
        crate::blockgen::write_case(&dir, crate::blockgen::CaseKind::DamBreak, 60, 36, 1).expect("generate");
        assert_eq!(props, VofProperties::from_case(&dir).expect("the generator's"));
        assert_eq!(ctrl, VofControls::from_case(&dir).expect("the generator's"));
        assert!(vof_thermal(&l, &props).expect("thermal").is_none());
        assert!(vof_ras(&l, &props, &ctrl).expect("ras").is_none());
        assert!(vof_phase_change(&l).expect("phase change").is_none());
        let hm = build_host_mesh(&vof_raw_mesh(&l).expect("mesh")).expect("host mesh");
        let f = vof_fields(&l, &hm).expect("fields");
        let gen = read_scalar_field(&dir.join("0").join("alpha.water"), hm.n_cells).expect("0/alpha.water");
        assert_eq!(f.alpha, gen, "the water column");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// SPEC-LIT 20.14: the shipped sloshing tank lowers strictly, its motion
    /// fits its mesh, and its roll is within 5 % of the first natural period.
    #[test]
    fn the_shipped_sloshing_tank_lowers_and_builds() {
        use crate::tank_motion::{MotionSource, TankMotion};
        let _g = permissive_test_guard();
        set_permissive(false);
        let case = crate::io::case_json::read_case_jsonc(&cases_dir().join("sloshingTank.jsonc")).expect("reads");
        let l = lower_for_vof(&case).expect("lowers");
        let ctrl = vof_controls(&l).expect("controls");
        assert!(ctrl.adjust_time_step && vof_properties(&l).is_ok());
        let hm = build_host_mesh(&vof_raw_mesh(&l).expect("mesh")).expect("host mesh");
        let alpha = vof_fields(&l, &hm).expect("fields");
        assert!(alpha.region_cells.iter().all(|n| *n > 0));
        let spec = vof_motion(&l).expect("the block").expect("a motion");
        TankMotion::new(&spec, &cases_dir()).and_then(|m| m.check_mesh(&hm)).expect("the mesh carries it");
        let MotionSource::Harmonics { dofs, .. } = &spec.source else { panic!("harmonics") };
        let k = std::f64::consts::PI / 1.0;
        let natural = 2.0 * std::f64::consts::PI / (9.81 * k * (k * 0.5_f64).tanh()).sqrt();
        assert!((dofs[5][0].period / natural - 1.0).abs() < 0.05, "{} against {natural}", dofs[5][0].period);
    }

    /// SPEC-LIT 20.20: the shipped nitrogen tank lowers strictly with every
    /// number from the table. The schema asks for the numbers of a case that
    /// names no fluid, not of one that does.
    #[test]
    fn the_shipped_nitrogen_tank_lowers_and_reads_in_the_schema() {
        let _g = permissive_test_guard();
        set_permissive(false);
        let case = crate::io::case_json::read_case_jsonc(&cases_dir().join("nitrogenTankAccurate.jsonc")).expect("reads");
        let l = lower_for_vof(&case).expect("lowers");
        let props = vof_properties(&l).expect("properties");
        let named = l.vof.as_ref().and_then(|v| v.fluid.as_ref()).expect("its fluid");
        assert!(named.values.len() == 11 && named.values.iter().all(|v| !v.own), "{named:?}");
        assert!((props.rho1 - 806.1).abs() < 0.1 && (props.sigma - 8.9e-3).abs() < 1e-4, "{props:?}");
        let hm = build_host_mesh(&vof_raw_mesh(&l).expect("mesh")).expect("host mesh");
        assert_eq!(vof_fields(&l, &hm).expect("fields").region_cells, vec![1250]);

        let s: Value = serde_json::from_str(&crate::io::case_json::emit_schema()).expect("JSON");
        let vof = &s["$defs"]["JsonVof"];
        let names = crate::saturation::FLUIDS.map(|f| f.name());
        assert_eq!(vof["properties"]["fluid"]["enum"], json!(names));
        assert_eq!(vof["properties"]["pressure"]["type"], json!("number"));
        assert!(vof.get("required").is_none() && vof["properties"].get("named").is_none(), "{vof}");
        assert_eq!(vof["if"], json!({ "not": { "required": ["fluid"] } }));
        assert_eq!(vof["then"]["required"], json!(["phases", "sigma"]));
        assert_eq!(vof["then"]["properties"]["phases"]["items"]["required"], json!(["name", "rho"]));
        assert_eq!(vof["then"]["properties"]["phaseChange"]["then"]["required"], json!(["TSat", "latentHeat"]));
        assert_eq!(vof["dependentRequired"], json!({ "fluid": ["pressure"], "pressure": ["fluid"] }));
        let models = s["$defs"]["JsonPhaseChange"]["oneOf"].as_array().expect("the models");
        let of = |name: &str| {
            let m = models.iter().find(|m| m["properties"]["model"]["const"] == name).expect(name);
            m["required"].clone()
        };
        assert_eq!(of("Lee"), json!(["model", "rEvap", "rCond"]));
        assert_eq!(of("InterfaceHeat"), json!(["model"]));
    }

    /// The raw mesh of a wedge case carries the case's own patch names, as
    /// `LoweredCase::build_host_mesh` gives them.
    #[test]
    fn a_wedge_case_keeps_its_boundary_names() {
        let _g = permissive_test_guard();
        set_permissive(false);
        let text = with(
            &base_json(),
            &[
                ("/mesh/wedge", json!({ "angle": 5 })),
                ("/mesh/bounds", json!({ "min": [0.1, 0, 0], "max": [0.2, 0, 0.1] })),
                ("/mesh/cells", json!([10, 1, 8])),
                (
                    "/mesh/boundaries",
                    json!({ "xmin": "leftWall", "xmax": "rightWall", "ymin": "back", "ymax": "front",
                            "zmin": "lowerWall", "zmax": "atmosphere" }),
                ),
                ("/patches/0/kind", json!("wedge")),
                ("/initial/regions", Value::Null),
            ],
        );
        let l = lower_text(&text).unwrap_or_else(|e| panic!("the wedge lowers: {e}"));
        let raw = vof_raw_mesh(&l).expect("raw mesh");
        let hm = build_host_mesh(&raw).expect("host mesh");
        let names = |hm: &HostMesh| hm.patches.iter().map(|p| p.name.clone()).collect::<Vec<_>>();
        assert_eq!(names(&hm), names(&l.build_host_mesh().expect("the lowered mesh")));
        assert!(hm.wedge.is_some(), "the wedge is not derived");
        vof_fields(&l, &hm).expect("fields");
    }

    /// L-J7: the JSONC spellings of SPEC-LIT 20.13, read and refused by their
    /// keys.
    #[test]
    fn the_jsonc_thinc_keys_are_read_and_refused_by_name() {
        use crate::vof_thinc::ThincSurface;
        let _g = permissive_test_guard();
        set_permissive(false);
        let div = |entries: &[(&str, &str)]| {
            let mut v = json!({ "default": "Gauss upwind", "div(rhoPhi,U)": "Gauss linearUpwind grad(U)" });
            for (k, to) in entries {
                v[*k] = json!(to);
            }
            v
        };
        let read = |entries: &[(&str, &str)], c_alpha: Value| -> Result<Option<ThincControls>> {
            vof_thinc(&lower_text(&with(
                &base_json(),
                &[("/numerics/div", div(entries)), ("/vof/alpha/cAlpha", c_alpha)],
            ))?)
        };
        let thinc = |beta: Scalar, surface| Some(ThincControls { beta, surface });
        let key = "div(phi,alpha.water)";

        assert_eq!(read(&[], json!(0.8)).expect("no THINC"), None);
        assert_eq!(read(&[(key, "Gauss linear")], json!(0.8)).expect("Gauss linear"), None);
        assert_eq!(read(&[(key, "Gauss THINC")], Value::Null).expect("THINC"), thinc(1.5, ThincSurface::Linear));
        assert_eq!(
            read(&[("div(phi,alpha)", "Gauss THINCQQ 2")], Value::Null).expect("THINCQQ"),
            thinc(2.0, ThincSurface::Quadratic)
        );
        let path = "numerics.div.div(phi,alpha.water)";
        let phirb = "div(phirb,alpha.water)";
        for (entries, c_alpha, wanted) in [
            (vec![(key, "Gauss THINC 0.3")], Value::Null, vec!["beta = 0.3", path, "SPEC-LIT 20.13"]),
            (vec![(key, "Gauss THINC abc")], Value::Null, vec!["beta", path, "SPEC-LIT 20.13"]),
            (vec![(key, "Gauss THINC 1.5 extra")], Value::Null, vec![path, "SPEC-LIT 20.13"]),
            (vec![(key, "Gauss THINC")], json!(0.8), vec!["vof.alpha.cAlpha", "SPEC-LIT 20.13"]),
            (
                vec![(key, "Gauss THINC"), (phirb, "Gauss linear")],
                Value::Null,
                vec!["numerics.div.div(phirb,alpha.water)", "SPEC-LIT 20.13"],
            ),
            (vec![(key, "Gauss upwind")], Value::Null, vec![path, "Gauss THINC <beta>", "Gauss THINCQQ <beta>"]),
            (vec![(phirb, "Gauss THINC 1.5")], Value::Null, vec!["numerics.div.div(phirb,alpha.water)", "Gauss linear"]),
        ] {
            let e = read(&entries, c_alpha).expect_err(&format!("{entries:?}")).to_string();
            for w in wanted {
                assert!(e.contains(w), "{entries:?}: {e} does not name {w}");
            }
        }
        // The default is not the alpha entry, whatever it spells.
        let default = with(&base_json(), &[("/numerics/div/default", json!("Gauss THINC 1.5"))]);
        assert!(!matches!(lower_text(&default).and_then(|l| vof_thinc(&l)), Ok(Some(_))), "a default turned THINC on");

        set_permissive(true);
        let both = [(key, "Gauss THINC"), (phirb, "Gauss linear")];
        let on = read(&both, json!(0.8)).expect("-permissive ignores what THINC does not read");
        set_permissive(false);
        assert_eq!(on, thinc(1.5, ThincSurface::Linear));
    }
}
