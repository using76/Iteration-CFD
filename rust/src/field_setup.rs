// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! Turning a parsed case field into a device field, and back again.
//!
//! Written from:
//!   SPEC-LIT.md section 4 (the single mixed-form boundary representation,
//!   which is our own design)
//!   SPEC-LIT.md section 13.4 - a setting the solver cannot honour must fail
//!     loudly; `-permissive` is the one escape hatch
//!   SPEC-LIT.md sections 15.2 and 15.5 - `nutLowRe` is `nu_t = 0`, and each
//!     field's own patch type decides whether it gets a wall treatment
//!   SPEC-LIT.md section 15.6 - the case's `C_mu` must reach the wall
//!     treatment as well as the model
//!   Launder & Spalding, *Comput. Methods Appl. Mech. Eng.* 3 (1974) 269-289
//!     - `k = 3/2 (I |U|)^2` and `epsilon = C_mu^{3/4} k^{3/2}/L`, the
//!     equilibrium relations the turbulence inlet conditions are named after
//!   Wilcox, *Turbulence Modeling for CFD* - `omega = k^{1/2}/(C_mu^{1/4} L)`,
//!     the same relation written for the specific dissipation rate
//! No GPL-licensed source was consulted.
//!
//! # What this file is for
//!
//! [`crate::io::fields`] gives a [`RawScalarField`] / [`RawVectorField`]: the
//! internal values plus, per patch, a *named* boundary condition with whatever
//! entries that name happens to carry. [`crate::field`] wants something quite
//! different: flat per-boundary-face arrays holding the Robin triple
//!
//! ```text
//! psi_b = fr*ref_value + (1 - fr)*(psi_P + ref_grad/Delta_b)
//! ```
//!
//! and nothing else. This module is the translation between the two, and it is
//! the *only* place in the solver where a boundary-condition name is looked at.
//! Once a field is on the device, every kernel sees the triple.
//!
//! # Why a named condition can always be reduced to the triple
//!
//! Because each named condition simply fixes where it sits on the Robin line:
//!
//! | Condition | `fr` | `ref_value` | `ref_grad` |
//! |---|---|---|---|
//! | `fixedValue` | 1 | the value | 0 |
//! | `zeroGradient` | 0 | 0 | 0 |
//! | `fixedGradient` | 0 | 0 | the gradient |
//! | `mixed` | as given | as given | as given |
//! | `inletOutlet` | recomputed each iteration from the face flux | inletValue | 0 |
//! | `calculated` | 1 | the value the file carried | 0 |
//! | `turbulentIntensityKineticEnergyInlet` | flux-switched | `3/2 (I \|U\|)^2` | 0 |
//! | `turbulentMixingLengthDissipationRateInlet` | flux-switched | `C_mu^{3/4} k^{3/2}/L` | 0 |
//! | `turbulentMixingLengthFrequencyInlet` | flux-switched | `k^{1/2}/(C_mu^{1/4} L)` | 0 |
//! | `pressureInletOutletVelocity` | flux-switched | `n (n.U)` | 0 |
//! | `fixedFluxPressure` | 0 | 0 | the gradient that carries the prescribed flux |
//! | `totalPressure` | 1 | `p0 - \|U\|^2/2` on inflow, `p0` on outflow | 0 |
//! | `prghPressure` | 1 | `p - rho_f (g . x_f)` (SPEC-LIT 120.7) | 0 |
//! | `prghTotalPressure` | 1 | `p0 - (1/2) rho_f \|U_f\|^2 - rho_f gh` on inflow, `p0 - rho_f gh` on outflow | 0 |
//! | `prghTotalHydrostaticPressure` | 1 | `ph_rgh,f - (1/2) rho_f \|U_f\|^2` on inflow, `ph_rgh,f` on outflow | 0 |
//! | `uniformDensityHydrostaticPressure` | 1 | `p_ref + rho_ref g . (x_f - x_ref) - rho_f gh` | 0 |
//! | `movingWallVelocity` | 1 | the wall velocity, normal component removed | 0 |
//! | `flowRateInletVelocity` | 1 | `-n Q/A` | 0 |
//! | `variableHeightFlowRate` | 1 outside `[lower, upper]`, else 0 | the bound crossed (SPEC-LIT 120.14) | 0 |
//! | `variableHeightFlowRateInletVelocity` | 1 | `-n a_f Q / sum a^2 \|S\|` | 0 |
//! | `outletPhaseMeanVelocity` | 1 | `U_P + (Umean - Ubar_alpha) n` | 0 |
//! | `phaseHydrostaticPressure` | `a_f` | `p_ref + rho g.(x_f - x_ref) - rho_f gh` | 0 |
//!
//! # When the derived conditions are evaluated
//!
//! *DESIGN.* The five conditions that read another field - the two turbulence
//! inlets, `totalPressure`, `pressureInletOutletVelocity` - are evaluated
//! **once, here, from the case's own initial fields**, and thereafter only
//! their value FRACTION is refreshed, from the face flux, by
//! [`update_inlet_outlet`] and its kernel twin. That is exact wherever the
//! condition is used in practice: an inlet at which `U` is a fixed value has
//! a `k`, an `epsilon` and an `omega` that do not change either. It is *not*
//! exact at an inlet whose velocity the solution itself sets, and this
//! paragraph, not a comment in a kernel, is where that is recorded. Making
//! them dynamic is a per-iteration kernel over the boundary and nothing in the
//! design here stands in its way.
//!
//! SPEC-LIT 120.7's four buoyant pressure names are derived conditions in the
//! same sense: evaluated once, here, from the case's initial fields - `rho_f`
//! from the initial `alpha` (or 1, the kinematic form), `U_f` from the initial
//! velocity - through [`BcInputs::prgh`]. In the absolute form under
//! [`BcInputs::vof_family`] (T20-VOF-01, docs/17 C12), `prghPressure`,
//! `prghTotalPressure` and `uniformDensityHydrostaticPressure` also record a
//! [`VofFamilyRule`], and `Vof::refresh_vof_family` rewrites their `rho_f`
//! from the face's current mixture density once per step; `U_f` and the
//! inflow decision stay the setup's. `prghTotalHydrostaticPressure`, the
//! kinematic form and any setup without `vof_family` are never refreshed.
//!
//! SPEC-LIT 120.14's four VOF-family names are NOT evaluated here: the setup
//! seeds them and builds a [`VofFamilyRule`] per patch, and
//! `Vof::refresh_vof_family` rewrites their triple from the current phase
//! fraction once per time step, through [`BcInputs::vof_family`].
//!
//! `symmetry`, `empty` and `cyclic` are not points on that line at all - they
//! are topology, and the kernels branch on [`BcKind`] for them. That is why
//! `bc_kind` is stored alongside the triple rather than being thrown away
//! after setup.
//!
//! # The two rules that are easy to get wrong
//!
//! 1. **The mesh wins on `empty`, `cyclic` and `symmetry`.** A field file may
//!    well say `fixedValue` on a patch the mesh declares `empty` - writing
//!    `zeroGradient` there is common too, and both are meaningless. Honour the
//!    topology; a Dirichlet condition on a 2-D front plane would pollute the
//!    solution with a boundary that does not physically exist.
//!
//! 2. **A patch missing from the field file is not an error.** It gets
//!    `Calculated` holding the internal value of its own cell, which is what a
//!    field written by a code that only lists non-default patches implies.
//!    Failing here would reject perfectly ordinary cases.

use std::collections::BTreeMap;

use crate::device::Gpu;
use crate::error::{Error, Result};
use crate::field::mapped::{MappedRule, TurbulentInletRule};
use crate::field::patch_mean::PatchMeanRule;
use crate::field::vof_family::{VofFamilyKind, VofFamilyRule};
use crate::field::{BcKind, GpuScalarField, GpuVectorField};
use crate::function1::{
    DeviceTimedPatch, DeviceTvMapped, F1, F1Clock, F1Kernels, F1Target, TimedPatch,
};
use crate::io::fields::{PatchFieldSpec, RawScalarField, RawVectorField};
use crate::mesh::{GpuMesh, HostMesh, PatchKind};
use crate::types::DVec3;
use crate::{Label, Scalar, Vec3};

// ==========================================================================
//  Host-side staging
// ==========================================================================

/// The boundary triple for one field, on the host, before upload.
///
/// Built patch by patch and uploaded once. Keeping it as plain `Vec`s rather
/// than writing into device memory piecemeal means one transfer per array
/// instead of one per patch, and it makes the whole thing testable without a
/// GPU.
#[derive(Debug, Clone)]
pub struct BoundaryTriple<T> {
    pub fr: Vec<Scalar>,
    pub ref_value: Vec<T>,
    pub ref_grad: Vec<T>,
    pub kind: Vec<Label>,
    /// The evaluated face value, so a field can be written back out without a
    /// device round trip if nothing has run yet.
    pub value: Vec<T>,
    /// `[12 n_bf]` the DirectionMixed block of SPEC-LIT 120.3,
    /// `F_xx F_xy F_xz F_yy F_yz F_zz r_x r_y r_z g_x g_y g_z` per boundary
    /// face, zero wherever the face does not carry one of the four tensorial
    /// names - `(120.3a)`'s `F`, `r` and `g`, packed for
    /// [`GpuVectorField::dm`].
    pub dm: Vec<Scalar>,
    /// SPEC-LIT 120.6: the Outlets II rules the setup built, one per patch
    /// carrying one of the five names. The caller refreshes them every outer
    /// iteration through `field_ops::update_patch_means_*`; empty for every
    /// field that carries none of the five.
    pub mean_rules: Vec<PatchMeanRule>,
    /// SPEC-LIT 120.10: the `mapped`/`mappedFixedValue` rules, one per patch,
    /// each with its sampled cells; refreshed every outer iteration through
    /// `field_ops::update_mapped_*`.
    pub mapped_rules: Vec<MappedRule>,
    /// SPEC-LIT 120.10: the `turbulentInlet` rules, one per patch; drawn
    /// every time step through `field_ops::advance_turbulent_inlet_*`.
    pub turbulent_rules: Vec<TurbulentInletRule>,
    /// SPEC-LIT 120.12: the synthetic LES inflow rules, one per patch of a
    /// vector field; drawn every time step through
    /// `field_ops::advance_synthetic_inlet_vector`.
    pub synthetic_rules: Vec<crate::field::synthetic::SyntheticRule>,
    /// SPEC-LIT 120.11: the `timeVaryingMappedFixedValue` rules, one per
    /// patch, each with its face values per time folder; uploaded into the
    /// [`TimedBcs`] the `*_timed` setup returns and applied after each
    /// `F1Clock::advance`.
    pub tv_rules: Vec<crate::field::tvmapped::TvMappedRule>,
    /// SPEC-LIT 120.2: `[n_bf]` the cyclic jump array `j_f` (120.2a) -
    /// `-J` on the owner patch of a jump pair, `+J` on its partner, zero on
    /// every other face (and on every face of a vector field).
    pub jump: Vec<Scalar>,
    /// SPEC-LIT 120.2: the flux-dependent pairs (fan, porousBafflePressure on
    /// a cyclic pair), re-evaluated once per corrector through
    /// `DeviceCyclicJumps::refresh`.
    pub jump_rules: Vec<crate::field::cyclic_jump::CyclicJumpRule>,
    /// SPEC-LIT 120.2: the field carries a jump pair of any kind, so its
    /// pressure assembly must add the jump source.
    pub has_jump: bool,
    /// SPEC-LIT 120.14: the VOF-family rules, one per patch carrying one of
    /// the four names; rewritten once per time step by
    /// `Vof::refresh_vof_family`. Empty unless the caller passed
    /// [`BcInputs::vof_family`].
    pub vof_rules: Vec<VofFamilyRule>,
}

impl<T: Copy + Default> BoundaryTriple<T> {
    fn new(n: usize) -> Self {
        Self {
            fr: vec![0.0; n],
            ref_value: vec![T::default(); n],
            ref_grad: vec![T::default(); n],
            kind: vec![BcKind::ZeroGradient as Label; n],
            value: vec![T::default(); n],
            dm: vec![0.0; 12 * n],
            mean_rules: Vec::new(),
            mapped_rules: Vec::new(),
            turbulent_rules: Vec::new(),
            synthetic_rules: Vec::new(),
            tv_rules: Vec::new(),
            jump: vec![0.0; n],
            jump_rules: Vec::new(),
            has_jump: false,
            vof_rules: Vec::new(),
        }
    }
}

/// SPEC-LIT 120.2: the device side of a scalar triple's cyclic jumps -
/// `None` for a field with no jump pair, so nothing is loaded or launched.
fn upload_cyclic_jump(
    gpu: &Gpu,
    has_jump: bool,
    rules: &[crate::field::cyclic_jump::CyclicJumpRule],
) -> Result<Option<crate::function1::DeviceCyclicJumps>> {
    if !has_jump {
        return Ok(None);
    }
    Ok(Some(crate::function1::DeviceCyclicJumps::upload(gpu, rules)?))
}

// ==========================================================================
//  What a derived condition needs from the rest of the case
// ==========================================================================

/// SPEC-LIT 120.7: what the buoyant pressure family is evaluated from.
///
/// All slices by flattened boundary face.
#[derive(Default, Clone, Copy)]
pub struct PrghInputs<'a> {
    /// The solver's own gravity.
    pub g: Vec3,
    /// Some: the absolute form (VOF), the face's mixture density. None: the
    /// kinematic form, `rho_f = 1`.
    pub rho_b: Option<&'a [Scalar]>,
    /// The face velocity, for (120.7c)/(120.7d).
    pub u_b: Option<&'a [Vec3]>,
    /// The hydrostatic `p_rgh`, for (120.7d).
    pub ph_rgh_b: Option<&'a [Scalar]>,
}

/// The other fields a boundary condition may be defined in terms of.
///
/// `turbulentIntensityKineticEnergyInlet` is `3/2 (I |U|)^2` and cannot be
/// built without `U`; the mixing-length inlets cannot be built without `k`.
/// Rather than have those conditions reach for a global, the caller says what
/// it has - and a condition that needs something absent produces an error
/// naming the field it wanted, which is the only honest answer.
///
/// All slices are indexed by **flattened boundary face**, the same indexing
/// `HostMesh::b_face_cells` uses.
#[derive(Default, Clone, Copy)]
pub struct BcInputs<'a> {
    /// Evaluated boundary velocity.
    pub u_b: Option<&'a [Vec3]>,
    /// Evaluated boundary `k`.
    pub k_b: Option<&'a [Scalar]>,
    /// Boundary flux, positive OUT of the domain. Decides inflow from outflow
    /// for `totalPressure`; the flux-switched conditions get their fraction
    /// from [`update_inlet_outlet`] instead.
    pub phi_b: Option<&'a [Scalar]>,
    /// `C_mu` **as the case set it**, not the built-in 0.09 - SPEC-LIT §15.6.
    /// `None` means the case did not override it.
    pub cmu: Option<Scalar>,
    /// The LAMINAR kinematic viscosity, which `fixedShearStress` divides its
    /// `tau` by - (120.3f) of SPEC-LIT 120.3. `None` refuses the name; no
    /// driver passes it for `U` yet (SPEC-LIT 120.3 records that). On `p` it
    /// is the Darcy term's of `porousBafflePressure`, (120.2h), and the
    /// drivers that pass [`Self::jumps`] pass it too.
    pub nu: Option<Scalar>,
    /// The caller refreshes the `advective` faces every step through
    /// `field::advective` (SPEC-LIT 120.4). False - the default, which every
    /// driver passes today - refuses the name: the condition is a Robin
    /// triple rewritten from a wave speed every outer iteration, and a setup
    /// that seeds it and walks away would leave the face frozen at its seed
    /// triple forever, which is the silent substitution §13.4 forbids.
    pub advective: bool,
    /// The caller refreshes the five pressure-driven velocity inlets of
    /// SPEC-LIT 120.5 every outer iteration through
    /// `field_ops::update_pressure_inlet_velocity`, and builds its flux with
    /// `momFluxIsPrescribed` answering FALSE for kinds `[41, 45]` - the two
    /// things `Simple::correct_outer` does, which is why `ofgpu-lowmach` and
    /// `ofgpu-buoyant` pass it. False - the default, which every other setup
    /// passes - refuses the five names: a frozen seed with `fr = 1` would be
    /// a fixed-velocity inlet under a pressure-inlet name (SPEC-LIT 13.4).
    pub pressure_inlet: bool,
    /// The caller refreshes the five Outlets II names of SPEC-LIT 120.6
    /// every outer iteration through `field_ops::update_patch_means_*` -
    /// `Simple::correct_outer` does, which is why `ofgpu-lowmach` and
    /// `ofgpu-buoyant` pass it for `U` and `p`. False - the default, which
    /// every other setup passes - refuses the five names: a seed with
    /// nothing to refresh it would freeze the face at its first value under
    /// a name that promises a patch integral (SPEC-LIT 13.4).
    pub patch_means: bool,
    /// The caller refreshes the `mapped`/`mappedFixedValue` patches of
    /// SPEC-LIT 120.10 every outer iteration through
    /// `field_ops::update_mapped_*` - `Simple::correct_outer` does, for `U`
    /// and `p`. False - the default - refuses the two names: a seed with
    /// nothing to refresh it would freeze the face at the plane's first
    /// sample under a name that promises the plane (SPEC-LIT 13.4).
    pub mapped: bool,
    /// The caller draws the `turbulentInlet` fluctuation of SPEC-LIT 120.10
    /// once per TIME STEP through `field_ops::advance_turbulent_inlet_*` -
    /// `Simple::begin_time_step` does, for `U`, and `ofgpu-lowmach` (without
    /// `-rigidBody`) and `ofgpu-buoyant` pass it for `U` in a transient run.
    /// False - the default - refuses the name: a frozen draw would be
    /// a fixed, randomly perturbed value under a name that promises a
    /// fluctuation (SPEC-LIT 13.4). The same opt-in covers SPEC-LIT 120.12's
    /// `turbulentDigitalFilterInlet` and `turbulentDFSEMInlet` on a vector
    /// field, drawn through `field_ops::advance_synthetic_inlet_vector` -
    /// which `Simple::begin_time_step` also calls.
    pub turbulent_inlet: bool,
    /// SPEC-LIT 120.7: what the four buoyant pressure names are evaluated
    /// from. `None` - the default, which every setup that solves no `p_rgh`
    /// passes - refuses the four names: a solver whose pressure is not the
    /// variable these conditions are written in would read a static `p` as a
    /// `p_rgh` and shift the level by `rho g . x` (SPEC-LIT 13.4). NOT routed
    /// through [`Self::u_b`]: a plain `totalPressure` must stay unreadable in
    /// kinematic units inside a VOF case, and the two families keep their own
    /// densities.
    pub prgh: Option<PrghInputs<'a>>,
    /// SPEC-LIT 120.8: the caller wires `Energy::set_thermal_walls` with
    /// `thermal_walls(T)` and calls `Energy::advance_lumped_masses` once per
    /// transient step. False - the default - refuses the three `Mixed`-kind
    /// names of the thermal family: their triple is rewritten from the face's
    /// CURRENT conductance every outer iteration, and a setup that seeds it
    /// and walks away would freeze the face at its seed forever (SPEC-LIT
    /// 13.4). `turbulentHeatFluxTemperature` is NOT gated on it - it rides
    /// §32.2's fixed-flux wiring, which every `Energy` already runs.
    pub thermal: bool,
    /// SPEC-LIT 120.2: the caller's PRESSURE loop honours a cyclic jump - it
    /// adds `ldu_ops::add_jump_source` to the assembly and, for the fan and
    /// porousBafflePressure pairs, calls `DeviceCyclicJumps::refresh` from
    /// the current flux once per corrector. `Simple::correct_outer` does
    /// both, and `ofgpu-lowmach` (without `-rigidBody`) and `ofgpu-buoyant`
    /// pass it for `p`. False - the default - refuses
    /// the jump names on a cyclic pair: a jump the matrix never sees would be
    /// read by the face value and the flux but not by the equation, a
    /// condition half applied (SPEC-LIT 13.4).
    pub jumps: bool,
    /// SPEC-LIT 120.14: the solver's phase-fraction field name, given by a
    /// caller that rewrites the four VOF-family names from the current phase
    /// fraction once per time step - `Vof::refresh_vof_family`, which
    /// `ofgpu-vof` runs. `None` - the default, which every other setup
    /// passes - refuses the four names: a seed nothing rewrites would freeze
    /// a rate or a level that the names promise follows the liquid
    /// (SPEC-LIT 13.4).
    pub vof_family: Option<&'a str>,
}

impl<'a> BcInputs<'a> {
    /// `C_mu`, defaulting to the Launder & Spalding value.
    fn cmu(&self) -> Scalar {
        self.cmu.unwrap_or(0.09)
    }
}

/// The per-face geometry and cross-field data one patch's conditions see.
struct PatchAux<'a> {
    /// `[n]` unit outward normals.
    normal: Vec<Vec3>,
    /// Total patch area, for `flowRateInletVelocity`.
    total_area: Scalar,
    /// The patch's face areas and their f64 sum, from `geom64` (SPEC-LIT
    /// 118.2) - what SPEC-LIT 120.8's power modes divide `Q` by and what
    /// a lump's `T_m^0` area-means over.
    mag64: Vec<f64>,
    /// The patch's face centres in f64 (SPEC-LIT §118.2's `geom64` view), for
    /// the condition evaluated at a coordinate - `fixedProfile` (SPEC-LIT
    /// 120.1) - and for (120.3g)'s `a x (x_f - origin)`.
    bc_f: Vec<DVec3>,
    /// The same face centres as STORED - LOCAL under `single` (SPEC-LIT
    /// 118.7) - for (120.7a)'s `gh = g . (x_f - O)`: the solver's own body
    /// force reads `m.b_cf`, so a `p_rgh` level written with world
    /// coordinates would differ from it by `rho g . O` (SPEC-LIT 120.7).
    bc_f_local: Vec<DVec3>,
    /// `[n]` the boundary delta coefficient of SPEC-LIT 2.4, the f64
    /// `geom64` value cast ONCE into `Scalar`, for (120.3a)'s `g/Delta_b`.
    delta_b: Vec<Scalar>,
    /// `[n]` unit outward normals normalised in f64 from the f64 `geom64`
    /// `b_sf` - the normals (120.3c), (120.3f) and (120.3g) build from
    /// (SPEC-LIT 120.3, §118.2); cast into `Scalar` only where a `dm` entry
    /// or the (120.3g) seed needs one.
    normal64: Vec<DVec3>,
    /// Where this patch starts in the flattened boundary arrays.
    at: usize,
    /// SPEC-LIT 120.14: `[n]` the cell behind each face (`b_face_cells`).
    cells: Vec<usize>,
    inputs: BcInputs<'a>,
}

impl<'a> PatchAux<'a> {
    fn build(m: &HostMesh, p: &crate::mesh::PatchInfo, inputs: BcInputs<'a>) -> Self {
        let mut normal = Vec::with_capacity(p.size);
        let mut total_area: Scalar = 0.0;

        for i in 0..p.size {
            // `.get`, not indexing: a synthetic mesh in a test may carry no
            // face areas, and a condition that does not use them must still
            // build. The ones that DO use them report a zero-area patch.
            let sf = m.b_sf.get(p.start + i).copied().unwrap_or_default();
            let a = sf.dot(sf).sqrt();
            total_area += a;
            normal.push(if a > 0.0 { sf * (1.0 / a) } else { Vec3::ZERO });
        }

        let cf = m.geom64();
        // `.get`, not indexing, for the same reason `b_sf` above is: a
        // synthetic mesh in a test may carry no face centres, and every
        // condition but `fixedProfile` must still build without them.
        // `bc_f` holds WORLD positions (SPEC-LIT 118.7): `cf.b_cf` is the
        // local view, so each face centre is shifted once here, and
        // `fixedProfile` and the rotating wall below read world coordinates
        // in both builds. The f64 build's `world64` is the identity, so the
        // values are HEAD's.
        let bc_f = (0..p.size)
            .map(|i| m.world64(cf.b_cf.get(p.start + i).copied().unwrap_or_default()))
            .collect();
        // SPEC-LIT 120.7: the same centres as stored, unshifted - (120.7a)'s
        // `gh` is taken on the LOCAL coordinate, the one the solver's own
        // body force reads.
        let bc_f_local = (0..p.size)
            .map(|i| cf.b_cf.get(p.start + i).copied().unwrap_or_default())
            .collect();
        // (120.3a)'s Delta_b and (120.3c)/(120.3f)/(120.3g)'s normals, both
        // from the f64 `geom64` view (SPEC-LIT 120.3), cast once - `.get`
        // again, so a synthetic test mesh with no stored geometry still
        // builds everything that does not read them.
        let delta_b = (0..p.size)
            .map(|i| cf.b_delta_coeffs.get(p.start + i).copied().unwrap_or(0.0) as Scalar)
            .collect();
        let normal64 = (0..p.size)
            .map(|i| {
                let sf = cf.b_sf.get(p.start + i).copied().unwrap_or_default();
                let a = (sf.x * sf.x + sf.y * sf.y + sf.z * sf.z).sqrt();
                if a > 0.0 {
                    DVec3::new(sf.x / a, sf.y / a, sf.z / a)
                } else {
                    DVec3::ZERO
                }
            })
            .collect();
        // SPEC-LIT 120.8: the f64 areas, and their f64 sum.
        let mag64: Vec<f64> = (0..p.size)
            .map(|i| cf.b_mag_sf.get(p.start + i).copied().unwrap_or(0.0))
            .collect();

        Self {
            normal,
            total_area,
            mag64,
            bc_f,
            bc_f_local,
            delta_b,
            normal64,
            at: p.start,
            cells: (0..p.size)
                .map(|i| m.b_face_cells.get(p.start + i).copied().unwrap_or(0) as usize)
                .collect(),
            inputs,
        }
    }

    fn u(&self, i: usize, patch: &str, wanted_by: &str) -> Result<Vec3> {
        match self.inputs.u_b {
            Some(u) => Ok(u.get(self.at + i).copied().unwrap_or_default()),
            None => Err(needs(patch, wanted_by, "U")),
        }
    }

    fn k(&self, i: usize, patch: &str, wanted_by: &str) -> Result<Scalar> {
        match self.inputs.k_b {
            Some(k) => Ok(k.get(self.at + i).copied().unwrap_or(0.0)),
            None => Err(needs(patch, wanted_by, "k")),
        }
    }

    /// Sf points OUT, so an inward flux is negative. With no flux loaded, the
    /// velocity's own normal component decides; with neither, outflow.
    fn is_inflow(&self, i: usize) -> bool {
        if let Some(phi) = self.inputs.phi_b {
            return phi.get(self.at + i).copied().unwrap_or(0.0) < 0.0;
        }
        if let Some(u) = self.inputs.u_b {
            let un = u.get(self.at + i).copied().unwrap_or_default();
            return un.dot(self.normal[i]) < 0.0;
        }
        false
    }

    /// The same test for the prgh total forms (SPEC-LIT 120.7): `phi_b[f] < 0`
    /// where the flux is given, else [`PrghInputs::u_b`]'s `u_b[f] . n_f < 0`.
    /// The drivers hand the total forms their velocity HERE - not in
    /// [`BcInputs::u_b`], which the plain `totalPressure` alone keeps reading,
    /// so [`Self::is_inflow`] would judge every face outflow in them.
    fn is_inflow_prgh(&self, i: usize, prgh: &PrghInputs<'_>) -> bool {
        if let Some(phi) = self.inputs.phi_b {
            return phi.get(self.at + i).copied().unwrap_or(0.0) < 0.0;
        }
        if let Some(u) = prgh.u_b {
            let un = u.get(self.at + i).copied().unwrap_or_default();
            return un.dot(self.normal[i]) < 0.0;
        }
        false
    }
}

fn needs(patch: &str, condition: &str, field: &str) -> Error {
    Error::Field {
        field: patch.to_string(),
        msg: format!(
            "{condition} is defined in terms of `{field}`, and this setup was              given no `{field}` to evaluate it from"
        ),
    }
}

/// What the mesh insists on, regardless of what the field file says.
///
/// Returns `None` when the patch is an ordinary one and the field file's
/// opinion should stand.
fn topology_override(kind: PatchKind) -> Option<BcKind> {
    match kind {
        PatchKind::Empty => Some(BcKind::Empty),
        PatchKind::Cyclic | PatchKind::Processor => Some(BcKind::Cyclic),
        // SPEC-LIT 119.2: a wedge patch carries the rotational self-couple,
        // `BcKind::Wedge`, on every field whatever the field file says.
        PatchKind::Wedge => Some(BcKind::Wedge),
        PatchKind::Symmetry => Some(BcKind::Symmetry),
        // SPEC-LIT S47.4: a conjugate interface is topologically coupled, but
        // WHICH condition it carries is the field's business - `T` gets
        // `CoupledTemperature` from `crate::cht`, and any other field on the
        // thermal mesh gets whatever it asked for. Forcing `BcKind::Cyclic`
        // here would route the face through `fldCorrectBcScalar`'s cyclic
        // branch, which interpolates `psi[nbr]` and cannot represent the
        // `R_c` jump (S47.3).
        PatchKind::Interface => None,
        PatchKind::Wall | PatchKind::Generic => None,
    }
}

/// Expand a patch entry that may be uniform, empty, or per-face.
///
/// A uniform entry is written once in the file and applies to every face; an
/// absent one means the condition does not use it. Both are normal, so neither
/// is an error - but a list of the *wrong* non-zero length is a real mistake
/// in the case and is reported.
fn spread<T: Copy>(src: &[T], n: usize, fill: T, what: &str, patch: &str) -> Result<Vec<T>> {
    match src.len() {
        0 => Ok(vec![fill; n]),
        1 => Ok(vec![src[0]; n]),
        k if k == n => Ok(src.to_vec()),
        k => Err(Error::Field {
            field: patch.to_string(),
            msg: format!("{what} has {k} values but the patch has {n} faces"),
        }),
    }
}

// ==========================================================================
//  Function1 boundary conditions (SPEC-LIT 120.1)
// ==========================================================================

/// The run a time-varying Function1 condition is set up for (SPEC-LIT 120.1).
#[derive(Debug, Clone, Copy)]
pub struct F1Setup<'a> {
    pub t_start: f64,
    pub t_end: f64,
    pub case_dir: Option<&'a std::path::Path>,
}

/// The time-varying patches of one field on the device; a driver calls
/// `apply_*` after each `F1Clock::advance` (SPEC-LIT 120.1).
pub struct TimedBcs {
    patches: Vec<DeviceTimedPatch>,
    /// SPEC-LIT 120.11: the `timeVaryingMappedFixedValue` patches, applied
    /// after the Function1 patches on the same clock.
    tv: Vec<DeviceTvMapped>,
}

impl TimedBcs {
    pub fn upload(gpu: &Gpu, patches: &[TimedPatch]) -> Result<Self> {
        Self::upload_with_tv(gpu, patches, &[])
    }

    /// As [`Self::upload`], plus the `timeVaryingMappedFixedValue` rules of
    /// SPEC-LIT 120.11.
    pub fn upload_with_tv(
        gpu: &Gpu,
        patches: &[TimedPatch],
        tv: &[crate::field::tvmapped::TvMappedRule],
    ) -> Result<Self> {
        Ok(Self {
            patches: patches
                .iter()
                .map(|p| DeviceTimedPatch::upload(gpu, p))
                .collect::<Result<Vec<_>>>()?,
            tv: tv
                .iter()
                .map(|r| DeviceTvMapped::upload(gpu, r))
                .collect::<Result<Vec<_>>>()?,
        })
    }

    pub fn len(&self) -> usize {
        self.patches.len() + self.tv.len()
    }

    pub fn is_empty(&self) -> bool {
        self.patches.is_empty() && self.tv.is_empty()
    }

    /// Each patch writes `f.ref_value` or `f.ref_grad` by its `F1Target`.
    pub fn apply_scalar(
        &self,
        gpu: &Gpu,
        k: &F1Kernels,
        clock: &F1Clock,
        f: &mut GpuScalarField,
    ) -> Result<()> {
        for p in &self.patches {
            match p.target() {
                F1Target::RefValue => p.apply_scalar(gpu, k, clock, &mut f.ref_value)?,
                F1Target::RefGrad => p.apply_scalar(gpu, k, clock, &mut f.ref_grad)?,
                // SPEC-LIT 120.2: a uniformJump pair's half.
                F1Target::Jump => p.apply_scalar(gpu, k, clock, &mut f.jump)?,
            }
        }
        for p in &self.tv {
            p.apply_scalar(gpu, k, clock, &mut f.ref_value)?;
        }
        Ok(())
    }

    /// Each patch writes `f.ref_value` or `f.ref_grad` by its `F1Target`.
    pub fn apply_vector(
        &self,
        gpu: &Gpu,
        k: &F1Kernels,
        clock: &F1Clock,
        f: &mut GpuVectorField,
    ) -> Result<()> {
        for p in &self.patches {
            match p.target() {
                F1Target::RefValue => p.apply_vector(gpu, k, clock, &mut f.ref_value)?,
                F1Target::RefGrad => p.apply_vector(gpu, k, clock, &mut f.ref_grad)?,
                // SPEC-LIT 120.2: a jump is a pressure's; the vector setup
                // never builds one.
                F1Target::Jump => {
                    return Err(Error::Config(
                        "a cyclic jump on a vector field: SPEC-LIT 120.2 puts it on \
                         the pressure only"
                            .to_string(),
                    ))
                }
            }
        }
        for p in &self.tv {
            p.apply_vector(gpu, k, clock, &mut f.ref_value)?;
        }
        Ok(())
    }
}

// ==========================================================================
//  Scalar fields
// ==========================================================================

/// What one Function1 condition fixes for a patch's faces: the kind it rides
/// as and the per-face entries of the triple (SPEC-LIT 120.1).
struct F1Seed<T> {
    kind: BcKind,
    fr: Vec<Scalar>,
    ref_value: Vec<T>,
    ref_grad: Vec<T>,
}

/// The refusal a time-varying Function1 gets from a setup path that does not
/// advance the clock (SPEC-LIT 120.1): running it at its first value would be
/// the silent substitution SPEC-LIT 13.4 forbids.
fn f1_needs_timed(setting: &str, field: &str, timed_entry: &str) -> Error {
    Error::Field {
        field: field.to_string(),
        msg: format!(
            "{setting}: the Function1 is time-varying, and this setup path does not \
             advance Function1 boundary conditions each time step, so the patch would \
             silently run at its first value forever - a constant runs anywhere; for a \
             time-varying one call {timed_entry}, which evaluates the patch at t_start \
             and returns the TimedBcs to apply after each F1Clock::advance \
             (SPEC-LIT 120.1)"
        ),
    }
}

/// A rank-3 value out of a patch entry's raw text, the same reading
/// `function1`'s own parameters take: any leading dimension set and
/// `uniform`/`constant` word skipped, then `(a b c)` (SPEC-LIT 120.1).
/// `pub(crate)`: `field::advective` reads `advective`'s vector `fieldInf`
/// with the same reader (SPEC-LIT 120.4).
pub(crate) fn f1_vec3(raw: &str, setting: &str, what: &str) -> Result<Vec3> {
    let mut tz = crate::io::tokenizer::Tokenizer::new(raw, setting);
    while tz.is_punct('[') || tz.is_word("uniform") || tz.is_word("constant") {
        if tz.is_punct('[') {
            while !tz.done() && !tz.is_punct(']') {
                tz.next()?;
            }
            tz.expect_punct(']')?;
        } else {
            tz.next()?;
        }
    }
    if tz.done() {
        return Err(Error::Config(format!("{setting}: {what} carries no value")));
    }
    tz.expect_punct('(')?;
    let v = Vec3::new(
        tz.expect_num()? as Scalar,
        tz.expect_num()? as Scalar,
        tz.expect_num()? as Scalar,
    );
    tz.expect_punct(')')?;
    Ok(v)
}

/// The last whitespace-separated token that parses as a number - the reading
/// `PatchFieldSpec::number` gives a scalar entry (SPEC-LIT 120.1).
fn f1_num(raw: &str) -> Option<f64> {
    raw.split_whitespace()
        .filter_map(|t| t.parse::<f64>().ok())
        .next_back()
}

/// `fixedProfile`'s argument, per face: `s_f = (d/|d|) . x_f - origin` with
/// `d` the entry's `direction` (required, not zero), `origin` defaulting to
/// 0 and `x_f` the face centre in f64 (SPEC-LIT 120.1).
fn f1_profile_argument(
    entries: &BTreeMap<String, String>,
    n: usize,
    patch: &str,
    field: &str,
    aux: &PatchAux,
) -> Result<Vec<f64>> {
    let setting = format!("{field}: boundaryField/{patch}/direction");
    let raw_d = entries.get("direction").ok_or_else(|| Error::Field {
        field: field.to_string(),
        msg: format!("{setting}: fixedProfile needs a `direction` entry and the patch has none"),
    })?;
    let d = f1_vec3(raw_d, &setting, "direction")?;
    let d = DVec3::new(d.x as f64, d.y as f64, d.z as f64);
    let len = (d.x * d.x + d.y * d.y + d.z * d.z).sqrt();
    if !(len > 0.0) {
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!("{setting}: fixedProfile's `direction` must not be zero"),
        });
    }
    let d = d * (1.0 / len);
    let origin = match entries.get("origin") {
        None => 0.0,
        Some(raw) => f1_num(raw).ok_or_else(|| {
            Error::Field {
                field: field.to_string(),
                msg: format!(
                    "{field}: boundaryField/{patch}/origin: origin: \"{raw}\" is not a number"
                ),
            }
        })?,
    };
    Ok((0..n)
        .map(|i| d.dot(aux.bc_f[i]) - origin)
        .collect())
}

/// Reduce one patch's named condition to the Robin triple.
///
/// `internal` is the wall-adjacent cell value for each face of this patch,
/// used only as the fallback for `Calculated` when the file carried no
/// `value` entry.
/// The six Function1 conditions of SPEC-LIT 120.1 on a scalar field,
/// resolved before the static arms: a constant IS its static twin with the
/// value `F(0)` fed into the same arm, so it is bitwise today's condition; a
/// time-varying one is refused where the clock does not advance, and seeded
/// at `t_start` where it does. `Ok(None)` when the name is not one of the
/// six, or for `uniformFixedGradient` with no `uniformGradient` entry - the
/// static arm's `gradient` path, unchanged.
#[allow(clippy::too_many_arguments)]
fn f1_seed_scalar(
    spec: &PatchFieldSpec,
    n: usize,
    patch: &str,
    field: &str,
    aux: &PatchAux,
    f1: Option<&F1Setup>,
    timed: &mut Vec<TimedPatch>,
) -> Result<Option<F1Seed<Scalar>>> {
    let name = spec.type_name.as_str();
    let (key, kind) = match name {
        "uniformFixedValue" => ("uniformValue", BcKind::FixedValue),
        "uniformFixedGradient" => ("uniformGradient", BcKind::FixedGradient),
        "uniformInletOutlet" => ("uniformInletValue", BcKind::InletOutlet),
        "uniformTotalPressure" => ("p0", BcKind::TotalPressure),
        "fixedProfile" => ("profile", BcKind::FixedValue),
        _ => return Ok(None),
    };
    let setting = format!("{field}: boundaryField/{patch}/{key}");
    let entries = crate::function1::patch_entries(spec, &setting)?;
    let Some(f) = F1::parse(&entries, key, 1, &setting, f1.and_then(|s| s.case_dir))? else {
        // No entry under this key: `uniformGradient` is optional and falls
        // through to the static arm; the other five keys are required.
        if kind == BcKind::FixedGradient {
            return Ok(None);
        }
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!("{setting}: {name} needs a `{key}` entry and the patch has none"),
        });
    };

    // `fixedProfile` is never timed: it is a Function1 of a face coordinate,
    // evaluated once here by the host twin (SPEC-LIT 120.1).
    if name == "fixedProfile" {
        let s = f1_profile_argument(&entries, n, patch, field, aux)?;
        let lo = s.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        f.check_range(lo, hi)?;
        let ref_value = s.iter().map(|&si| f.eval(si)[0] as Scalar).collect();
        return Ok(Some(F1Seed {
            kind,
            fr: vec![1.0; n],
            ref_value,
            ref_grad: vec![0.0; n],
        }));
    }

    if f.is_constant() {
        // The condition is exactly its static twin with the value F(0)
        // (SPEC-LIT 120.1): the value feeds the arm the static twin runs, so
        // the arithmetic - and the result - is today's, bit for bit.
        let v = f.eval(0.0)[0] as Scalar;
        let seed = match kind {
            BcKind::FixedGradient => F1Seed {
                kind,
                fr: vec![0.0; n],
                ref_value: vec![0.0; n],
                ref_grad: vec![v; n],
            },
            BcKind::TotalPressure => {
                let mut ref_value = vec![v; n];
                for (i, rv) in ref_value.iter_mut().enumerate() {
                    if aux.is_inflow(i) {
                        let mag = aux.u(i, patch, "uniformTotalPressure")?.mag();
                        *rv = v - 0.5 * mag * mag;
                    }
                }
                F1Seed {
                    kind,
                    fr: vec![1.0; n],
                    ref_value,
                    ref_grad: vec![0.0; n],
                }
            }
            // fixedValue and inletOutlet both seed fr = 1 at the value.
            _ => F1Seed {
                kind,
                fr: vec![1.0; n],
                ref_value: vec![v; n],
                ref_grad: vec![0.0; n],
            },
        };
        return Ok(Some(seed));
    }

    // Time-varying from here (SPEC-LIT 120.1).
    let Some(fs) = f1 else {
        return Err(f1_needs_timed(&setting, field, "setup_scalar_field_timed"));
    };
    f.check_range(fs.t_start, fs.t_end)?;
    Ok(Some(scalar_timed_seed(
        &f, kind, n, patch, aux, fs, timed,
    )?))
}

/// The `TimedPatch` a time-varying scalar condition seeds its triple with:
/// `target_{f} = base_f + w_f*F(t)` rounded once, the triple at `t_start`
/// being what the device writes at `t_start` (SPEC-LIT 120.1).
#[allow(clippy::too_many_arguments)]
fn scalar_timed_seed(
    f: &F1,
    kind: BcKind,
    n: usize,
    patch: &str,
    aux: &PatchAux,
    fs: &F1Setup,
    timed: &mut Vec<TimedPatch>,
) -> Result<F1Seed<Scalar>> {
    // base and w per SPEC-LIT 120.1's table. `uniformTotalPressure`'s base
    // is the existing arm's ref value at p_total = 0, which is bitwise the
    // arm's value because p0 + (-q) = p0 - q exactly in IEEE; every other
    // condition here has base 0 and w 1.
    let (target, base, w) = match kind {
        BcKind::TotalPressure => {
            let mut base = vec![0.0; n];
            for (i, b) in base.iter_mut().enumerate() {
                if aux.is_inflow(i) {
                    let mag = aux.u(i, patch, "uniformTotalPressure")?.mag();
                    *b = (0.0 - 0.5 * mag * mag) as f64;
                }
            }
            (F1Target::RefValue, base, vec![1.0; n])
        }
        BcKind::FixedGradient => (F1Target::RefGrad, vec![0.0; n], vec![1.0; n]),
        _ => (F1Target::RefValue, vec![0.0; n], vec![1.0; n]),
    };
    let tp = TimedPatch {
        patch: patch.to_string(),
        start: aux.at,
        n,
        n_t: 1,
        target,
        f: f.clone(),
        base,
        w,
    };
    let values = tp.host_values(fs.t_start);
    timed.push(tp);
    Ok(if target == F1Target::RefGrad {
        F1Seed {
            kind,
            fr: vec![0.0; n],
            ref_value: vec![0.0; n],
            ref_grad: values,
        }
    } else {
        F1Seed {
            kind,
            fr: vec![1.0; n],
            ref_value: values,
            ref_grad: vec![0.0; n],
        }
    })
}

// ==========================================================================
//  The cyclic jumps (SPEC-LIT 120.2)
// ==========================================================================

/// The four names that mean a jump across a cyclic pair (SPEC-LIT 120.2).
/// `fan` and `porousBafflePressure` keep their §52/§53 meaning on an open
/// patch; on one half of a cyclic pair they are the coupled jump.
const CYCLIC_JUMP_NAMES: [&str; 4] = ["fixedJump", "uniformJump", "fan", "porousBafflePressure"];

/// The keys whose text defines each jump - compared between the two halves
/// of a pair, which may both carry the entry (as OpenFOAM's own cases write
/// it) but may not disagree.
fn jump_keys(name: &str) -> &'static [&'static str] {
    match name {
        "fixedJump" => &["jump"],
        "uniformJump" | "fan" => &["jumpTable"],
        "porousBafflePressure" => &["D", "I", "length"],
        _ => &[],
    }
}

fn jump_refused(field: &str, patch: &str, msg: String) -> Error {
    Error::Field {
        field: field.to_string(),
        msg: format!("{patch}: {msg} (SPEC-LIT 120.2)"),
    }
}

/// SPEC-LIT 120.2: a jump name on a VECTOR field, refused by name before the
/// topology override would quietly read it as a plain cyclic couple.
fn refuse_vector_jump(spec: Option<&PatchFieldSpec>, patch: &str, field: &str) -> Result<()> {
    let Some(s) = spec else { return Ok(()) };
    let name = s.type_name.as_str();
    if CYCLIC_JUMP_NAMES.contains(&name) || name == "fanPressure" || name == "porousJumpPressure" {
        return Err(jump_refused(
            field,
            patch,
            format!(
                "`{name}` is a jump in the PRESSURE `p`; {field} is a vector field, \
                 which crosses a cyclic pair as the plain `cyclic` couple"
            ),
        ));
    }
    Ok(())
}

/// SPEC-LIT 120.2: write every cyclic pair's jump array, after the patch loop
/// has seeded each half as the plain couple `topology_override` makes it.
///
/// The pair `(a, b)` is taken from its owner `a`, the patch of the lower
/// index; face `k` of `a` pairs face `k` of `b`. The jump
/// `J = psi(b side) - psi(a side)` (120.2a) is read from `a`'s entry; `b`
/// may carry the same type with the defining entries absent or textually
/// equal, or be plain `cyclic`. The array gets `-J` on `a` and `+J` on `b`.
fn resolve_cyclic_jumps(
    out: &mut BoundaryTriple<Scalar>,
    m: &HostMesh,
    raw: &RawScalarField,
    inputs: &BcInputs,
    f1: Option<&F1Setup>,
    timed: &mut Vec<TimedPatch>,
) -> Result<()> {
    let field = raw.name.as_str();
    for (ia, pa) in m.patches.iter().enumerate() {
        if pa.kind != PatchKind::Cyclic {
            continue;
        }
        let sa = raw.spec(&pa.name)?;
        let ta = sa.map(|s| s.type_name.as_str()).unwrap_or("cyclic");

        // The open-patch spellings have no coupled meaning here.
        if ta == "fanPressure" || ta == "porousJumpPressure" {
            let coupled = if ta == "fanPressure" { "fan" } else { "porousBafflePressure" };
            return Err(jump_refused(
                field,
                &pa.name,
                format!(
                    "`{ta}` is the open-patch condition of SPEC-LIT {}; on a cyclic \
                     pair the jump is `{coupled}`",
                    if ta == "fanPressure" { "52" } else { "53.3" }
                ),
            ));
        }
        let a_jump = CYCLIC_JUMP_NAMES.contains(&ta);

        let Some(ib) = pa.nbr_patch else {
            if a_jump {
                return Err(jump_refused(
                    field,
                    &pa.name,
                    format!("`{ta}` needs a cyclic pair, and this cyclic patch names no neighbourPatch"),
                ));
            }
            continue;
        };
        if ib == ia {
            if a_jump {
                return Err(jump_refused(
                    field,
                    &pa.name,
                    format!("`{ta}` needs two patches, and this cyclic patch is paired with itself"),
                ));
            }
            continue;
        }
        let pb = &m.patches[ib];
        let sb = raw.spec(&pb.name)?;
        let tb = sb.map(|s| s.type_name.as_str()).unwrap_or("cyclic");
        let b_jump = CYCLIC_JUMP_NAMES.contains(&tb);

        if ib < ia {
            // `pa` is the neighbour half; the owner half `pb` was resolved
            // already, unless the jump is written here only.
            if b_jump || !a_jump {
                continue;
            }
            return Err(jump_refused(
                field,
                &pa.name,
                format!(
                    "`{ta}` is written on the neighbour half of the pair and `{}` (the \
                     owner, first in the boundary list) is `{tb}`; the jump \
                     J = psi({}) - psi({}) is read from the owner's entry, so write it there",
                    pb.name, pa.name, pb.name
                ),
            ));
        }
        if !a_jump {
            // A jump on `b` only is refused when the loop reaches `b`.
            continue;
        }
        let sa = sa.expect("a jump name came from an entry");
        if b_jump && tb != ta {
            return Err(jump_refused(
                field,
                &pa.name,
                format!("the pair's two halves name different jumps, `{ta}` and `{tb}` on `{}`", pb.name),
            ));
        }
        if b_jump {
            let sb = sb.expect("a jump name came from an entry");
            for key in jump_keys(ta) {
                let in_b = sb.extra.get(*key).or_else(|| sb.dicts.get(*key));
                let in_a = sa.extra.get(*key).or_else(|| sa.dicts.get(*key));
                if in_b.is_some() && in_b != in_a {
                    return Err(jump_refused(
                        field,
                        &pa.name,
                        format!(
                            "`{key}` differs between the pair's halves `{}` and `{}`; the \
                             jump is read from the owner `{}`, so the neighbour's entry \
                             must be absent or the same",
                            pa.name, pb.name, pa.name
                        ),
                    ));
                }
            }
        }
        if !crate::field::is_pressure_field(field) {
            return Err(jump_refused(
                field,
                &pa.name,
                format!(
                    "`{ta}` is a jump in the PRESSURE `p`, whose assembly is the only one \
                     that adds the jump source; on {field} it would reach the face value \
                     and never the matrix"
                ),
            ));
        }
        if !inputs.jumps {
            return Err(jump_refused(
                field,
                &pa.name,
                format!(
                    "`{ta}` needs a pressure loop that adds the jump source and refreshes \
                     a flux law each corrector (`BcInputs::jumps`, which \
                     `Simple::correct_outer` honours), and this setup was not given one"
                ),
            ));
        }

        let n = pa.size;
        let (a0, b0) = (pa.start, pb.start);
        let setting = |key: &str| format!("{field}: boundaryField/{}/{key}", pa.name);
        let mut jj: Vec<Scalar> = vec![0.0; n];

        match ta {
            "fixedJump" => {
                let Some(text) = sa.extra.get("jump") else {
                    return Err(jump_refused(
                        field,
                        &pa.name,
                        "fixedJump needs a `jump` entry and the patch has none".to_string(),
                    ));
                };
                jj = scalar_entry_faces(text, "jump", n, &pa.name, field)?;
            }
            "uniformJump" => {
                let st = setting("jumpTable");
                let entries = crate::function1::patch_entries(sa, &st)?;
                let Some(f) = F1::parse(&entries, "jumpTable", 1, &st, f1.and_then(|s| s.case_dir))?
                else {
                    return Err(jump_refused(
                        field,
                        &pa.name,
                        "uniformJump needs a `jumpTable` entry and the patch has none".to_string(),
                    ));
                };
                if f.is_constant() {
                    jj = vec![f.eval(0.0)[0] as Scalar; n];
                } else {
                    let Some(fs) = f1 else {
                        return Err(f1_needs_timed(&st, field, "setup_scalar_field_timed"));
                    };
                    f.check_range(fs.t_start, fs.t_end)?;
                    // (120.2f): base 0, w = -1 on the owner and +1 on its
                    // partner, so the two halves round the same F(t).
                    for (start, name, w) in [(a0, &pa.name, -1.0), (b0, &pb.name, 1.0)] {
                        timed.push(TimedPatch {
                            patch: name.clone(),
                            start,
                            n,
                            n_t: 1,
                            target: F1Target::Jump,
                            f: f.clone(),
                            base: vec![0.0; n],
                            w: vec![w; n],
                        });
                    }
                    let tp = &timed[timed.len() - 1];
                    jj = tp.host_values(fs.t_start);
                }
            }
            "fan" | "porousBafflePressure" => {
                let law = if ta == "fan" {
                    let st = setting("jumpTable");
                    let entries = crate::function1::patch_entries(sa, &st)?;
                    let Some(f) = F1::parse(&entries, "jumpTable", 1, &st, f1.and_then(|s| s.case_dir))?
                    else {
                        return Err(jump_refused(
                            field,
                            &pa.name,
                            "fan on a cyclic pair needs a `jumpTable` entry (the jump as a \
                             Function1 of the face's normal velocity) and the patch has none"
                                .to_string(),
                        ));
                    };
                    crate::field::cyclic_jump::refuse_unbounded_table(&f, &st)?;
                    crate::field::cyclic_jump::JumpLaw::Fan(f)
                } else {
                    let what = "porousBafflePressure";
                    let d = sa.required_number("D", &pa.name, what)? as f64;
                    let i = sa.required_number("I", &pa.name, what)? as f64;
                    let l = sa.required_number("length", &pa.name, what)? as f64;
                    if !(d >= 0.0) || !(i >= 0.0) || !(l >= 0.0) {
                        return Err(jump_refused(
                            field,
                            &pa.name,
                            format!(
                                "porousBafflePressure: D = {d}, I = {i} and length = {l} must \
                                 be non-negative - a negative resistance would push the flow"
                            ),
                        ));
                    }
                    let nu = if d != 0.0 {
                        let Some(nu) = inputs.nu else {
                            return Err(jump_refused(
                                field,
                                &pa.name,
                                "porousBafflePressure with D > 0 needs the laminar viscosity \
                                 nu (`BcInputs::nu`) for its Darcy term nu D length, and this \
                                 setup was given none"
                                    .to_string(),
                            ));
                        };
                        nu as f64
                    } else {
                        0.0
                    };
                    crate::field::cyclic_jump::JumpLaw::Porous {
                        r_visc: nu * d * l,
                        r_inert: 0.5 * i * l,
                    }
                };
                let rule = crate::field::cyclic_jump::CyclicJumpRule {
                    patch: pa.name.clone(),
                    nbr_patch: pb.name.clone(),
                    owner_start: a0,
                    nbr_start: b0,
                    n,
                    law,
                };
                // The seed is the law at the flux the caller hands in, or at
                // rest; the first corrector's refresh replaces it.
                let zero = vec![0.0 as Scalar; m.n_boundary_faces];
                let phi = inputs.phi_b.unwrap_or(&zero);
                let pairs = rule.jumps(phi, &m.b_mag_sf);
                for (k, (ja, jb)) in pairs.into_iter().enumerate() {
                    out.jump[a0 + k] = ja;
                    out.jump[b0 + k] = jb;
                }
                out.jump_rules.push(rule);
                out.has_jump = true;
                continue;
            }
            _ => unreachable!("CYCLIC_JUMP_NAMES holds four names"),
        }
        for (k, &j) in jj.iter().enumerate() {
            out.jump[a0 + k] = -j;
            out.jump[b0 + k] = j;
        }
        out.has_jump = true;
    }
    Ok(())
}

// ==========================================================================
//  The buoyant pressure family (SPEC-LIT 120.7)
// ==========================================================================

/// The widened entries one buoyant pressure face value is built from, read
/// once per patch (SPEC-LIT 120.7): `p` for (120.7b), `p0` for (120.7c), and
/// `rhoRef`/`pRefValue`/`pRefPoint` for (120.7e). The gravity itself rides
/// [`PrghInputs::g`], the solver's own.
struct PrghEntry {
    /// (120.7b)'s `p` or (120.7c)'s `p0`.
    p: f64,
    /// (120.7e)'s `pRefValue`.
    pref: f64,
    /// (120.7e)'s `rhoRef`.
    rho_ref: f64,
    /// (120.7e)'s `pRefPoint`, a WORLD position - only its difference with
    /// the world face centre enters.
    x_ref: DVec3,
}

fn prgh_missing(name: &str, field: &str, patch: &str, key: &str) -> Error {
    Error::Field {
        field: field.to_string(),
        msg: format!(
            "{field}: boundaryField/{patch}/{key}: `{name}` needs a `{key}` \
             entry and the patch has none (SPEC-LIT 120.7)"
        ),
    }
}

/// The one refusal every face of the patch would repeat, written once: what
/// the caller's [`PrghInputs`] must carry for this name, and the `rho` /
/// `ph_rgh` entries naming the solver's own fields.
fn prgh_inputs<'a>(
    spec: &PatchFieldSpec,
    name: &str,
    patch: &str,
    field: &str,
    aux: &'a PatchAux<'a>,
) -> Result<&'a PrghInputs<'a>> {
    let prgh = aux.inputs.prgh.as_ref().ok_or_else(|| Error::Field {
        field: field.to_string(),
        msg: format!(
            "{field}: boundaryField/{patch}: `{name}` is refused - it is \
             written in the solved `p_rgh`, and this setup was given \
             BcInputs::prgh = None, so there is no `p_rgh` to write it in \
             (SPEC-LIT 120.7)"
        ),
    })?;
    let total = matches!(name, "prghTotalPressure" | "prghTotalHydrostaticPressure");
    if total && prgh.u_b.is_none() {
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!(
                "{field}: boundaryField/{patch}: `{name}` is defined in \
                 terms of `U`, and this setup was given no `U` to evaluate \
                 it from (SPEC-LIT 120.7)"
            ),
        });
    }
    if name == "prghTotalHydrostaticPressure" && prgh.ph_rgh_b.is_none() {
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!(
                "{field}: boundaryField/{patch}: `{name}` is defined in \
                 terms of `ph_rgh`, and this setup was given no `ph_rgh` to \
                 evaluate it from (SPEC-LIT 120.7)"
            ),
        });
    }
    // The density and the hydrostatic field are the solver's own: an entry
    // naming any other field is a substitution SPEC-LIT 13.4 forbids.
    for (key, wanted) in [("rho", "rho"), ("ph_rgh", "ph_rgh")] {
        if let Some(raw) = spec.extra.get(key) {
            let given = raw.split_whitespace().next_back().unwrap_or(raw);
            if given != wanted {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!(
                        "{field}: boundaryField/{patch}/{key}: `{name}` reads \
                         the solver's own `{wanted}`, and the patch names \
                         `{given}` (SPEC-LIT 120.7)"
                    ),
                });
            }
        }
    }
    Ok(prgh)
}

/// The widened entries one buoyant pressure patch reads, per name (SPEC-LIT
/// 120.7): every `Scalar` entry widened once, so the per-face arithmetic is
/// f64 end to end.
fn prgh_entry(spec: &PatchFieldSpec, name: &str, patch: &str, field: &str) -> Result<PrghEntry> {
    let number = |key: &str| -> Result<f64> {
        match spec.number(key, patch)? {
            Some(v) => Ok(v as f64),
            None => Err(prgh_missing(name, field, patch, key)),
        }
    };
    Ok(match name {
        "prghPressure" => PrghEntry {
            p: number("p")?,
            pref: 0.0,
            rho_ref: 0.0,
            x_ref: DVec3::ZERO,
        },
        "prghTotalPressure" => PrghEntry {
            p: number("p0")?,
            pref: 0.0,
            rho_ref: 0.0,
            x_ref: DVec3::ZERO,
        },
        // (120.7d) reads no entry of its own: `ph_rgh,f` is the caller's.
        "prghTotalHydrostaticPressure" => PrghEntry {
            p: 0.0,
            pref: 0.0,
            rho_ref: 0.0,
            x_ref: DVec3::ZERO,
        },
        _ => PrghEntry {
            p: 0.0,
            pref: number("pRefValue")?,
            rho_ref: number("rhoRef")?,
            x_ref: match spec.extra.get("pRefPoint") {
                Some(_) => {
                    let v = required_vec3(spec, "pRefPoint", patch, field, name)?;
                    DVec3::new(v.x as f64, v.y as f64, v.z as f64)
                }
                None => return Err(prgh_missing(name, field, patch, "pRefPoint")),
            },
        },
    })
}

/// `|U_f|^2 = U_x^2 + U_y^2 + U_z^2` of face `i`, widened, from
/// [`PrghInputs::u_b`] (zero without one) - the one place both the setup's
/// dynamic term and the refreshed rule's `inflow_u2` take it from.
fn prgh_face_u2(aux: &PatchAux<'_>, i: usize, prgh: &PrghInputs<'_>) -> f64 {
    let u = prgh.u_b.map_or(Vec3::ZERO, |u| u[aux.at + i]);
    u.x as f64 * u.x as f64 + u.y as f64 * u.y as f64 + u.z as f64 * u.z as f64
}

/// (120.7a)-(120.7e) on face `i`, in the operation order SPEC-LIT 120.7
/// writes them: f64 end to end, the `Scalar` inputs widened once, the result
/// rounded once by the caller's cast.
fn prgh_face_value(name: &str, aux: &PatchAux<'_>, i: usize, e: &PrghEntry, prgh: &PrghInputs<'_>) -> f64 {
    let at = aux.at + i;
    // (120.7a) on the STORED (local) centre: the solver's own body force
    // reads `m.b_cf`, so the level is written against the same origin.
    let x = aux.bc_f_local[i];
    let g = prgh.g;
    let (gx, gy, gz) = (g.x as f64, g.y as f64, g.z as f64);
    let gh = gx * x.x + gy * x.y + gz * x.z;
    let r = prgh.rho_b.map_or(1.0, |rho| rho[at] as f64);
    // The Bernoulli term `(0.5 rho_f) |U_f|^2` of the two total forms.
    let dynamic = || (0.5 * r) * prgh_face_u2(aux, i, prgh);
    match name {
        // (120.7b): p_rgh = p - rho_f gh_f.
        "prghPressure" => e.p - r * gh,
        // (120.7c): inflow p0 - (1/2) rho_f |U|^2 - rho_f gh; outflow the
        // same without the dynamic term - the fluid leaving carries its
        // kinetic energy out with it. The inflow test reads
        // [`PrghInputs::u_b`], the velocity the caller actually handed the
        // family.
        "prghTotalPressure" => {
            if aux.is_inflow_prgh(i, prgh) {
                (e.p - dynamic()) - r * gh
            } else {
                e.p - r * gh
            }
        }
        // (120.7d): the caller's hydrostatic `ph_rgh`, less the dynamic term
        // on inflow - the same [`PrghInputs::u_b`] test.
        "prghTotalHydrostaticPressure" => {
            let ph = prgh.ph_rgh_b.map_or(0.0, |ph| ph[at] as f64);
            if aux.is_inflow_prgh(i, prgh) {
                ph - dynamic()
            } else {
                ph
            }
        }
        // (120.7e): both `x_f` and `x_ref` are WORLD positions - only their
        // difference enters.
        _ => {
            let xw = aux.bc_f[i];
            let dx = xw.x - e.x_ref.x;
            let dy = xw.y - e.x_ref.y;
            let dz = xw.z - e.x_ref.z;
            let gdr = gx * dx + gy * dy + gz * dz;
            (e.pref + e.rho_ref * gdr) - r * gh
        }
    }
}

// ==========================================================================
//  The VOF family (SPEC-LIT 120.14)
// ==========================================================================

/// The four VOF-family names (SPEC-LIT 120.14).
fn is_vof_family(name: &str) -> bool {
    matches!(
        name,
        "variableHeightFlowRate"
            | "variableHeightFlowRateInletVelocity"
            | "outletPhaseMeanVelocity"
            | "phaseHydrostaticPressure"
    )
}

/// SPEC-LIT 120.14's refusal shape: the field, the patch, the name, and the
/// section.
fn vof_refused(field: &str, patch: &str, name: &str, why: String) -> Error {
    Error::Field {
        field: field.to_string(),
        msg: format!("{field}: boundaryField/{patch}: `{name}` {why} (SPEC-LIT 120.14)"),
    }
}

/// One patch's [`VofFamilyRule`], every refusal of SPEC-LIT 120.14 checked
/// once for the patch: the caller's opt-in, the field the name belongs on,
/// the entries the name is defined by, and an `alpha` / `phaseFraction`
/// entry naming the solver's own phase fraction.
fn vof_family_rule(
    spec: &PatchFieldSpec,
    n: usize,
    patch: &str,
    field: &str,
    aux: &PatchAux,
    vector: bool,
) -> Result<VofFamilyRule> {
    let name = spec.type_name.as_str();
    let Some(alpha) = aux.inputs.vof_family else {
        return Err(vof_refused(
            field,
            patch,
            name,
            "is refused - its triple is rewritten from the current phase \
             fraction once per time step by Vof::refresh_vof_family, and this \
             setup was given BcInputs::vof_family = None, so nothing would"
                .into(),
        ));
    };
    let on_vector = matches!(
        name,
        "variableHeightFlowRateInletVelocity" | "outletPhaseMeanVelocity"
    );
    if on_vector != vector {
        let (is, other) = if on_vector { ("vector", "scalar") } else { ("scalar", "vector") };
        return Err(vof_refused(
            field,
            patch,
            name,
            format!("is a {is} condition and {field} is a {other} field"),
        ));
    }
    if name == "variableHeightFlowRate" && field != alpha {
        return Err(vof_refused(
            field,
            patch,
            name,
            format!("is the phase fraction's own condition and belongs on {alpha}, not {field}"),
        ));
    }
    if name == "phaseHydrostaticPressure" && field != "p_rgh" {
        return Err(vof_refused(
            field,
            patch,
            name,
            format!("is written in the solved p_rgh and belongs on p_rgh, not {field}"),
        ));
    }
    // The phase fraction the rates and the level are weighted by is the
    // solver's own: an entry naming any other field is a substitution
    // SPEC-LIT 13.4 forbids.
    for key in ["alpha", "phaseFraction"] {
        if let Some(raw) = spec.extra.get(key) {
            let given = raw.split_whitespace().next_back().unwrap_or(raw);
            if given != alpha {
                return Err(vof_refused(
                    field,
                    patch,
                    name,
                    format!("reads the solver's own phase fraction {alpha}, and its `{key}` names `{given}`"),
                ));
            }
        }
    }
    let number = |key: &str| -> Result<Scalar> {
        spec.number(key, patch)?.ok_or_else(|| {
            vof_refused(field, patch, name, format!("needs a `{key}` entry and the patch has none"))
        })
    };
    // The two rates are Function1 entries (SPEC-LIT 120.1), CONSTANT here:
    // the refresh runs on the host from the solver's state and no clock.
    let rate = |key: &str| -> Result<f64> {
        let setting = format!("{field}: boundaryField/{patch}/{key}");
        let entries = crate::function1::patch_entries(spec, &format!("{field}: boundaryField/{patch}"))?;
        let Some(f) = F1::parse(&entries, key, 1, &setting, None)? else {
            return Err(vof_refused(field, patch, name, format!("needs a `{key}` entry and the patch has none")));
        };
        if !f.is_constant() {
            return Err(vof_refused(
                field,
                patch,
                name,
                format!("takes a constant `{key}`; a time-varying Function1 is not read here"),
            ));
        }
        Ok(f.eval(0.0)[0])
    };
    let kind = match name {
        "variableHeightFlowRate" => {
            let lower = number("lowerBound")?;
            let upper = number("upperBound")?;
            if !(0.0 <= lower && lower <= upper && upper <= 1.0) {
                return Err(vof_refused(
                    field,
                    patch,
                    name,
                    format!(
                        "needs 0 <= lowerBound <= upperBound <= 1, and the patch gives \
                         lowerBound {lower} and upperBound {upper}"
                    ),
                ));
            }
            VofFamilyKind::VariableHeightFlowRate { lower, upper }
        }
        "variableHeightFlowRateInletVelocity" => {
            VofFamilyKind::VariableHeightFlowRateInletVelocity { flow_rate: rate("flowRate")? }
        }
        "outletPhaseMeanVelocity" => VofFamilyKind::OutletPhaseMeanVelocity { u_mean: rate("Umean")? },
        _ => {
            let rho = number("rho")? as f64;
            let p_ref = number("pRefValue")? as f64;
            if !spec.extra.contains_key("pRefPoint") {
                return Err(vof_refused(field, patch, name, "needs a `pRefPoint` entry and the patch has none".into()));
            }
            let v = required_vec3(spec, "pRefPoint", patch, field, name)?;
            let x_ref = DVec3::new(v.x as f64, v.y as f64, v.z as f64);
            VofFamilyKind::PhaseHydrostaticPressure { rho, p_ref, x_ref }
        }
    };
    Ok(VofFamilyRule {
        kind,
        patch: patch.to_string(),
        start: aux.at,
        size: n,
        cells: aux.cells.clone(),
        normal: aux.normal64.clone(),
        mag_sf: aux.mag64.clone(),
        x_world: aux.bc_f.clone(),
        x_local: aux.bc_f_local.clone(),
        inflow_u2: Vec::new(),
    })
}

// ==========================================================================
//  The thermal family (SPEC-LIT 120.8)
// ==========================================================================

/// SPEC-LIT 120.8: which of the family's modes one patch entry names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ThermalMode {
    /// `externalWallHeatFluxTemperature` `mode flux` - `H = 0`, `q_in = q`.
    Flux,
    /// `mode power` (or `heatSource power`) - `H = 0`, `q_in = Q/A`.
    Power,
    /// `mode coefficient` - `h`/`Ta`/`emissivity`/layers, `q_in = 0`.
    Coefficient,
    /// `lumpedMassTemperature` - the lump's per-step film, `q_in = 0`.
    Lump,
    /// `totalFlowRateAdvectiveDiffusive` - (120.8h)'s `H`, `T_ref = T_in`.
    Danckwerts,
}

/// One patch's parsed thermal entries (SPEC-LIT 120.8) - the helper BOTH
/// `scalar_patch`'s seed and [`thermal_walls`] read, so each patch is parsed
/// exactly once and the two can never disagree about an entry.
struct ThermalEntry {
    mode: ThermalMode,
    /// The prescribed heat, W/m^2 INTO the domain: `q` (flux), `Q/A`
    /// (power), else 0.
    q_in: f64,
    /// The outer film coefficient, W/(m^2 K); 0 in the flux/power modes.
    h: f64,
    ta: f64,
    emissivity: f64,
    /// (120.8a), summed by `crate::cht::layered_resistance`.
    r_layers: f64,
    /// A lump's `mass*Cp`, J/K.
    mass_cp: f64,
    /// A lump's `T_m^0`, the f64 area mean of the patch's `value`.
    t0: f64,
    /// A Danckwerts face's `T_in`.
    t_in: f64,
}

/// SPEC-LIT 120.8's refusal shape: every thermal-entry refusal names the
/// condition, the offending key or mode, and the section.
fn thermal_refused(name: &str, patch: &str, field: &str, what: &str) -> Error {
    Error::Field {
        field: field.to_string(),
        msg: format!(
            "{field}: boundaryField/{patch}: `{name}` is refused - {what} \
             (SPEC-LIT 120.8)"
        ),
    }
}

/// One NUMBER of a thermal condition (SPEC-LIT 120.8). `None` when the key
/// is absent, so the mode decides whether that is a refusal.
fn thermal_number(
    spec: &PatchFieldSpec,
    name: &str,
    key: &str,
    patch: &str,
    field: &str,
) -> Result<Option<f64>> {
    let Some(raw) = spec.extra.get(key) else {
        return Ok(None);
    };
    let last = raw
        .split_whitespace()
        .filter_map(|t| t.parse::<f64>().ok())
        .next_back();
    match last {
        Some(v) => Ok(Some(v)),
        None => Err(thermal_refused(
            name,
            patch,
            field,
            &format!("`{key}: \"{raw}\"` is not a number"),
        )),
    }
}

/// [`thermal_number`], with a refusal rather than `None` when the key is
/// missing: a condition defined by its `h` cannot be built without one.
fn thermal_required(
    spec: &PatchFieldSpec,
    name: &str,
    key: &str,
    patch: &str,
    field: &str,
) -> Result<f64> {
    match thermal_number(spec, name, key, patch, field)? {
        Some(v) => Ok(v),
        None => Err(thermal_refused(
            name,
            patch,
            field,
            &format!("the condition needs a `{key}` entry and the patch has none"),
        )),
    }
}

/// One WORD of a thermal condition - `mode` or `heatSource`.
fn thermal_word(
    spec: &PatchFieldSpec,
    name: &str,
    key: &str,
    patch: &str,
    field: &str,
) -> Result<Option<String>> {
    match spec.extra.get(key) {
        None => Ok(None),
        Some(raw) => {
            let w = raw.trim().trim_end_matches(';').trim();
            if w.is_empty() || w.chars().any(|c| c.is_whitespace()) {
                return Err(thermal_refused(
                    name,
                    patch,
                    field,
                    &format!("`{key}: \"{raw}\"` is not one word"),
                ));
            }
            Ok(Some(w.to_string()))
        }
    }
}

/// One scalarList of a thermal condition - `thicknessLayers`/`kappaLayers`,
/// written `(0.01 0.02)` or `2(0.01 0.02)`. Absent is an empty list.
fn thermal_list(
    spec: &PatchFieldSpec,
    name: &str,
    key: &str,
    patch: &str,
    field: &str,
) -> Result<Vec<f64>> {
    let Some(raw) = spec.extra.get(key) else {
        return Ok(Vec::new());
    };
    let mut t = raw.trim().trim_end_matches(';').trim();
    // An optional leading count, OpenFOAM's `2(0.01 0.02)`.
    if let Some(open) = t.find('(') {
        if t[..open].trim().parse::<usize>().is_ok() {
            t = &t[open..];
        }
    }
    if !(t.starts_with('(') && t.ends_with(')')) {
        return Err(thermal_refused(
            name,
            patch,
            field,
            &format!("`{key}: \"{raw}\"` is not a list - write `(0.01 0.02)` or `2(0.01 0.02)`"),
        ));
    }
    t[1..t.len() - 1]
        .split_whitespace()
        .map(|w| {
            w.parse::<f64>()
                .map_err(|_| thermal_refused(name, patch, field, &format!("`{key}: \"{w}\"` is not a number")))
        })
        .collect()
}

/// An entry the patch's own mode does not read (SPEC-LIT 120.8's refusal
/// list): `h`/`Ta`/`emissivity`/the layers under `flux`/`power`, `q`/`Q`
/// under `coefficient`.
fn thermal_not_read(
    spec: &PatchFieldSpec,
    name: &str,
    patch: &str,
    field: &str,
    keys: &[&str],
) -> Result<()> {
    for k in keys {
        if spec.extra.contains_key(*k) {
            return Err(thermal_refused(
                name,
                patch,
                field,
                &format!("the patch's mode does not read `{k}`, and it carries one"),
            ));
        }
    }
    Ok(())
}

/// SPEC-LIT 120.8: parse one thermal patch entry, validating every input the
/// family's "Inputs and refusals" paragraph names. `mags` is the patch's f64
/// face areas - what a power mode divides `Q` by and what a lump's `T_m^0`
/// area-means over.
fn thermal_entry(
    spec: &PatchFieldSpec,
    n: usize,
    mags: &[f64],
    patch: &str,
    field: &str,
) -> Result<ThermalEntry> {
    let name = spec.type_name.as_str();
    let area: f64 = mags.iter().sum();
    let mut e = ThermalEntry {
        mode: ThermalMode::Flux,
        q_in: 0.0,
        h: 0.0,
        ta: 0.0,
        emissivity: 0.0,
        r_layers: 0.0,
        mass_cp: 0.0,
        t0: 0.0,
        t_in: 0.0,
    };
    let finite_positive = |v: f64, key: &str| -> Result<()> {
        if !v.is_finite() || v <= 0.0 {
            return Err(thermal_refused(
                name,
                patch,
                field,
                &format!("`{key} = {v}` is not finite and positive"),
            ));
        }
        Ok(())
    };
    let power_area = |q: f64| -> Result<f64> {
        if !(area > 0.0) {
            return Err(thermal_refused(
                name,
                patch,
                field,
                "the patch has zero area, and a power mode divides its heat by it",
            ));
        }
        Ok(q / area)
    };
    match name {
        "externalWallHeatFluxTemperature" => {
            e.mode = match thermal_word(spec, name, "mode", patch, field)? {
                None => {
                    return Err(thermal_refused(
                        name,
                        patch,
                        field,
                        "the condition needs a `mode` entry and the patch has none",
                    ))
                }
                Some(w) => match w.as_str() {
                    "flux" => ThermalMode::Flux,
                    "power" => ThermalMode::Power,
                    "coefficient" => ThermalMode::Coefficient,
                    other => {
                        return Err(thermal_refused(
                            name,
                            patch,
                            field,
                            &format!("`mode {other}` is not one of flux, power, coefficient"),
                        ))
                    }
                },
            };
            match e.mode {
                ThermalMode::Flux => {
                    thermal_not_read(
                        spec,
                        name,
                        patch,
                        field,
                        &["h", "Ta", "emissivity", "thicknessLayers", "kappaLayers"],
                    )?;
                    e.q_in = thermal_required(spec, name, "q", patch, field)?;
                }
                ThermalMode::Power => {
                    thermal_not_read(
                        spec,
                        name,
                        patch,
                        field,
                        &["h", "Ta", "emissivity", "thicknessLayers", "kappaLayers"],
                    )?;
                    e.q_in = power_area(thermal_required(spec, name, "Q", patch, field)?)?;
                }
                ThermalMode::Coefficient => {
                    thermal_not_read(spec, name, patch, field, &["q", "Q"])?;
                    e.h = thermal_required(spec, name, "h", patch, field)?;
                    e.ta = thermal_required(spec, name, "Ta", patch, field)?;
                    finite_positive(e.h, "h")?;
                    finite_positive(e.ta, "Ta")?;
                    e.emissivity =
                        thermal_number(spec, name, "emissivity", patch, field)?.unwrap_or(0.0);
                    if !(0.0..=1.0).contains(&e.emissivity) {
                        return Err(thermal_refused(
                            name,
                            patch,
                            field,
                            &format!("`emissivity = {}` is outside [0, 1]", e.emissivity),
                        ));
                    }
                    // (120.8a), summed by (S47.11)'s own rule - which
                    // refuses two lengths and a non-positive kappa.
                    let th = thermal_list(spec, name, "thicknessLayers", patch, field)?;
                    let ka = thermal_list(spec, name, "kappaLayers", patch, field)?;
                    if !(th.is_empty() && ka.is_empty()) {
                        let to_scalar = |v: &[f64]| v.iter().map(|x| *x as Scalar).collect::<Vec<_>>();
                        e.r_layers = crate::cht::layered_resistance(&to_scalar(&th), &to_scalar(&ka))
                            .map_err(|m| {
                                thermal_refused(
                                    name,
                                    patch,
                                    field,
                                    &format!("the layers are refused: {m}"),
                                )
                            })? as f64;
                    }
                }
                _ => unreachable!("externalWallHeatFluxTemperature has only three modes"),
            }
        }
        "turbulentHeatFluxTemperature" => {
            e.mode = match thermal_word(spec, name, "heatSource", patch, field)? {
                None => {
                    return Err(thermal_refused(
                        name,
                        patch,
                        field,
                        "the condition needs a `heatSource` entry and the patch has none",
                    ))
                }
                Some(w) => match w.as_str() {
                    "flux" => ThermalMode::Flux,
                    "power" => ThermalMode::Power,
                    other => {
                        return Err(thermal_refused(
                            name,
                            patch,
                            field,
                            &format!("`heatSource {other}` is not one of flux, power"),
                        ))
                    }
                },
            };
            let q = thermal_required(spec, name, "q", patch, field)?;
            e.q_in = match e.mode {
                ThermalMode::Flux => q,
                _ => power_area(q)?,
            };
        }
        "lumpedMassTemperature" => {
            e.mode = ThermalMode::Lump;
            let mass = thermal_required(spec, name, "mass", patch, field)?;
            let cp = thermal_required(spec, name, "Cp", patch, field)?;
            finite_positive(mass, "mass")?;
            finite_positive(cp, "Cp")?;
            e.mass_cp = mass * cp;
            // `T_m^0`: the f64 area mean of the patch's `value`, spread
            // over the faces. Required.
            let vals: Vec<f64> = match spec.value.len() {
                0 => {
                    return Err(thermal_refused(
                        name,
                        patch,
                        field,
                        "the condition needs a `value` entry (the lump's `T_m^0`) and \
                         the patch has none",
                    ))
                }
                1 => vec![spec.value[0] as f64; n],
                k if k == n => spec.value.iter().map(|v| *v as f64).collect(),
                k => {
                    return Err(thermal_refused(
                        name,
                        patch,
                        field,
                        &format!("`value` has {k} values but the patch has {n} faces"),
                    ))
                }
            };
            let (mut sa, mut sb) = (0.0f64, 0.0f64);
            for (i, v) in vals.iter().enumerate() {
                let a = mags.get(i).copied().unwrap_or(0.0);
                sa += a;
                sb += a * v;
            }
            if !(sa > 0.0) {
                return Err(thermal_refused(
                    name,
                    patch,
                    field,
                    "the patch has zero area, and a lump's `T_m^0` is its area mean",
                ));
            }
            e.t0 = sb / sa;
        }
        "totalFlowRateAdvectiveDiffusive" => {
            e.mode = ThermalMode::Danckwerts;
            if spec.inlet_value.is_empty() {
                return Err(thermal_refused(
                    name,
                    patch,
                    field,
                    "the condition needs an `inletValue` entry and the patch has none",
                ));
            }
            if spec.inlet_value.len() != 1 {
                return Err(thermal_refused(
                    name,
                    patch,
                    field,
                    "`inletValue` is a uniform entry",
                ));
            }
            e.t_in = spec.inlet_value[0] as f64;
        }
        _ => unreachable!("thermal_entry called on a non-thermal name"),
    }
    Ok(e)
}

#[allow(clippy::too_many_arguments)]
fn scalar_patch(
    spec: Option<&PatchFieldSpec>,
    n: usize,
    patch: &str,
    field: &str,
    mesh_kind: PatchKind,
    internal: &[Scalar],
    aux: &PatchAux,
    out: &mut BoundaryTriple<Scalar>,
    at: usize,
    f1: Option<&F1Setup>,
    timed: &mut Vec<TimedPatch>,
    pending: &mut Vec<PendingMean>,
) -> Result<()> {
    // Topology first: a field file cannot argue with an empty patch.
    if let Some(forced) = topology_override(mesh_kind) {
        for i in 0..n {
            out.kind[at + i] = forced as Label;
            out.fr[at + i] = 0.0;
            out.ref_value[at + i] = 0.0;
            out.ref_grad[at + i] = 0.0;
            out.value[at + i] = internal[i];
        }
        return Ok(());
    }

    let Some(spec) = spec else {
        // Not named in the file. Hold the internal value.
        for i in 0..n {
            out.kind[at + i] = BcKind::Calculated as Label;
            out.fr[at + i] = 1.0;
            out.ref_value[at + i] = internal[i];
            out.ref_grad[at + i] = 0.0;
            out.value[at + i] = internal[i];
        }
        return Ok(());
    };

    // SPEC-LIT 120.2: the two cyclic jumps exist only across a cyclic pair,
    // which `topology_override` above has already handed to the jump
    // post-pass. Anywhere else the name would fall through to the static arm
    // as a plain `Cyclic` kind on a face with no partner - refused by name.
    // (`fan` and `porousBafflePressure` keep their §52/§53 meaning here.)
    if matches!(spec.type_name.as_str(), "fixedJump" | "uniformJump") {
        return Err(jump_refused(
            field,
            patch,
            format!(
                "`{}` is a jump across a cyclic pair, and this patch is not one half \
                 of a pair (the mesh types it {:?})",
                spec.type_name, mesh_kind
            ),
        ));
    }

    // SPEC-LIT 120.1: the six Function1 conditions resolve here, before the
    // static arms - a constant IS its static twin (its value feeds the same
    // arm, bitwise), and a time-varying one is refused where the clock does
    // not advance and seeded at t_start where it does.
    if let Some(seed) = f1_seed_scalar(spec, n, patch, field, aux, f1, timed)? {
        for i in 0..n {
            out.kind[at + i] = seed.kind as Label;
            out.fr[at + i] = seed.fr[i];
            out.ref_value[at + i] = seed.ref_value[i];
            out.ref_grad[at + i] = seed.ref_grad[i];
            out.value[at + i] =
                seed.fr[i] * seed.ref_value[i] + (1.0 - seed.fr[i]) * internal[i];
        }
        return Ok(());
    }

    // SPEC-LIT 120.3: the wall and slip family is a VECTOR condition -
    // including the two names `BcKind::from_name` maps to `FixedValue`, so
    // the check is on the NAME, before any kind is derived from it. SPEC-LIT
    // 120.5: so is the velocity-inlet family - all eight names, three of
    // which map to `FixedValue` and would slip past the kind arm below.
    if matches!(
        spec.type_name.as_str(),
        "directionMixed"
            | "partialSlip"
            | "fixedNormalSlip"
            | "fixedShearStress"
            | "rotatingWallVelocity"
            | "translatingWallVelocity"
            | "surfaceNormalFixedValue"
            | "cylindricalInletVelocity"
            | "swirlFlowRateInletVelocity"
            | "pressureInletVelocity"
            | "pressureInletUniformVelocity"
            | "pressureDirectedInletVelocity"
            | "pressureDirectedInletOutletVelocity"
            | "pressureInletOutletParSlipVelocity"
            | "atmBoundaryLayerInletVelocity"
            | "turbulentDigitalFilterInlet"
            | "turbulentDFSEMInlet"
    ) {
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!(
                "{patch}: `{}` is a vector condition and {field} is a scalar field",
                spec.type_name
            ),
        });
    }

    // SPEC-LIT 120.10: the recycled inflow, before the static arms - all
    // three names map to `FixedValue` and would be read as a plain fixed
    // value at the `value` entry there. The face is a fixed value whose
    // refValue the caller's refresh rewrites (BcInputs::mapped,
    // BcInputs::turbulent_inlet); a mapped seed is written by the post-pass
    // `resolve_mapped_*` once the sampled cells are known.
    if is_recycled_inflow(spec.type_name.as_str()) {
        let seed = recycled_inflow(spec, n, at, patch, field, 1, aux)?;
        for i in 0..n {
            let v = if seed.values.is_empty() { internal[i] } else { seed.values[i] };
            out.kind[at + i] = BcKind::FixedValue as Label;
            out.fr[at + i] = 1.0;
            out.ref_value[at + i] = v;
            out.ref_grad[at + i] = 0.0;
            out.value[at + i] = v;
        }
        out.mapped_rules.extend(seed.mapped);
        out.turbulent_rules.extend(seed.turbulent);
        return Ok(());
    }

    // SPEC-LIT 120.11: the inflow database, before the static arms for the
    // same reason - the name maps to `FixedValue`. The face is a fixed value
    // seeded at t_start and rewritten after each `F1Clock::advance` by the
    // returned `TimedBcs`; a path with no clock refuses it by name.
    if spec.type_name == "timeVaryingMappedFixedValue" {
        let rule =
            crate::field::tvmapped::build_rule(spec, at, patch, field, 1, &aux.bc_f, f1)?;
        let v = rule.host_values(f1.map_or(0.0, |s| s.t_start));
        for i in 0..n {
            let x = v[i];
            out.kind[at + i] = BcKind::FixedValue as Label;
            out.fr[at + i] = 1.0;
            out.ref_value[at + i] = x;
            out.ref_grad[at + i] = 0.0;
            out.value[at + i] = x;
        }
        out.tv_rules.push(rule);
        return Ok(());
    }

    // SPEC-LIT 120.14: the VOF family's two scalar names, before the static
    // arms for the same reason - both map to `Mixed`, and their triple is
    // rewritten from the current phase fraction once per time step by
    // `Vof::refresh_vof_family`, which the caller's `BcInputs::vof_family`
    // promises. The seed is zero-gradient (`fr = 0`); the refresh runs
    // before any face is evaluated.
    if is_vof_family(spec.type_name.as_str()) {
        let rule = vof_family_rule(spec, n, patch, field, aux, false)?;
        for i in 0..n {
            out.kind[at + i] = BcKind::Mixed as Label;
            out.fr[at + i] = 0.0;
            out.ref_value[at + i] = 0.0;
            out.ref_grad[at + i] = 0.0;
            out.value[at + i] = internal[i];
        }
        out.vof_rules.push(rule);
        return Ok(());
    }

    // SPEC-LIT 120.6: the Outlets II family, before the static arms for the
    // same reason - the triple is rewritten once per outer iteration by
    // `update_patch_means_scalar`, so the setup only seeds it (the cell
    // value; `fr = 1` for the plain mean and the mapped inlet, `fr = 0` for
    // the switched mean and the extrapolated gradient) and parses the one
    // or two CONSTANT entries the kind is defined by. The caller's
    // `BcInputs::patch_means` promises the refresh; without it the names
    // are refused - a frozen seed under a name that promises a patch
    // integral is the silent substitution SPEC-LIT 13.4 forbids. The
    // source patch stays a NAME until the boundary builders resolve it
    // after the patch loop.
    if matches!(
        spec.type_name.as_str(),
        "fixedMean"
            | "fixedMeanOutletInlet"
            | "fixedFluxExtrapolatedPressure"
            | "outletMappedUniformInlet"
            | "matchedFlowRateOutletVelocity"
    ) {
        let name = spec.type_name.as_str();
        if !aux.inputs.patch_means {
            return Err(Error::Field {
                field: field.to_string(),
                msg: format!(
                    "{field}: boundaryField/{patch}: `{name}` is refused - its \
                     triple must be rewritten from the patch mean every outer \
                     iteration through update_patch_means_scalar, and this \
                     setup was given BcInputs::patch_means = false, so nothing \
                     would (SPEC-LIT 120.6)"
                ),
            });
        }
        if name == "matchedFlowRateOutletVelocity" {
            return Err(Error::Field {
                field: field.to_string(),
                msg: format!(
                    "{patch}: `{name}` is a vector condition and {field} is a \
                     scalar field (SPEC-LIT 120.6)"
                ),
            });
        }
        let base = format!("{field}: boundaryField/{patch}");
        let entries = crate::function1::patch_entries(spec, &base)?;
        let (target, fraction, src) = match name {
            "fixedMean" | "fixedMeanOutletInlet" => {
                let v = mean_number(&entries, "meanValue", &base, field, true, 0.0)?;
                (Vec3::new(v as Scalar, 0.0, 0.0), 1.0, None)
            }
            "outletMappedUniformInlet" => {
                let p = mean_patch_name(&entries, "outletPatch", &base, field)?;
                let fraction = mean_number(&entries, "fraction", &base, field, false, 1.0)?;
                let c = mean_number(&entries, "offset", &base, field, false, 0.0)?;
                (Vec3::new(c as Scalar, 0.0, 0.0), fraction, Some(p))
            }
            // `fixedFluxExtrapolatedPressure` - (120.6f) reads the cell's
            // own gradient; no entry of its own.
            _ => (Vec3::ZERO, 1.0, None),
        };
        let kind = BcKind::from_name(name, field, patch)?;
        let fr0 = match kind {
            BcKind::FixedMeanOutletInlet | BcKind::FixedFluxExtrapolatedPressure => 0.0,
            _ => 1.0,
        };
        for i in 0..n {
            out.kind[at + i] = kind as Label;
            out.fr[at + i] = fr0;
            out.ref_value[at + i] = internal[i];
            out.ref_grad[at + i] = 0.0;
            out.value[at + i] = internal[i];
        }
        pending.push(PendingMean {
            kind,
            patch: patch.to_string(),
            start: at,
            size: n,
            src,
            target,
            fraction: fraction as Scalar,
        });
        return Ok(());
    }

    // SPEC-LIT 120.7: the buoyant pressure family, before the static arms
    // for the same reason - `from_name` would silently ride `FixedValue` /
    // `TotalPressure` with a face value the static arm cannot compute. A
    // section-4 triple with `fr = 1` and `ref_grad = 0`, evaluated here from
    // the case's initial fields through `BcInputs::prgh` - see the module
    // header on when the derived conditions are evaluated. In the absolute
    // form under `BcInputs::vof_family` (T20-VOF-01, docs/17 C12) the patch
    // also records a [`VofFamilyRule`], so `Vof::refresh_vof_family`
    // rewrites its `rho_f` once per step; (120.7d) and the kinematic form
    // record none and keep this value.
    if matches!(
        spec.type_name.as_str(),
        "prghPressure"
            | "prghTotalPressure"
            | "prghTotalHydrostaticPressure"
            | "uniformDensityHydrostaticPressure"
    ) {
        let name = spec.type_name.as_str();
        let prgh = prgh_inputs(spec, name, patch, field, aux)?;
        let e = prgh_entry(spec, name, patch, field)?;
        let kind = BcKind::from_name(name, field, patch)?;
        for i in 0..n {
            let rv = prgh_face_value(name, aux, i, &e, prgh) as Scalar;
            out.kind[at + i] = kind as Label;
            out.fr[at + i] = 1.0;
            out.ref_value[at + i] = rv;
            out.ref_grad[at + i] = 0.0;
            out.value[at + i] = rv;
        }
        if prgh.rho_b.is_some() && aux.inputs.vof_family.is_some() && name != "prghTotalHydrostaticPressure" {
            let rule_kind = match name {
                "prghPressure" => VofFamilyKind::PrghPressure { p: e.p },
                "prghTotalPressure" => VofFamilyKind::PrghTotalPressure { p0: e.p },
                _ => VofFamilyKind::UniformDensityHydrostaticPressure {
                    p_ref: e.pref,
                    rho_ref: e.rho_ref,
                    x_ref: e.x_ref,
                },
            };
            let inflow_u2 = if name == "prghTotalPressure" {
                (0..n)
                    .map(|i| aux.is_inflow_prgh(i, prgh).then(|| prgh_face_u2(aux, i, prgh)))
                    .collect()
            } else {
                Vec::new()
            };
            out.vof_rules.push(VofFamilyRule {
                kind: rule_kind,
                patch: patch.to_string(),
                start: aux.at,
                size: n,
                cells: aux.cells.clone(),
                normal: aux.normal64.clone(),
                mag_sf: aux.mag64.clone(),
                x_world: aux.bc_f.clone(),
                x_local: aux.bc_f_local.clone(),
                inflow_u2,
            });
        }
        return Ok(());
    }

    // SPEC-LIT 120.8: the thermal family, before the static arms for the
    // same reason - three of the four names ride `Mixed` with a triple
    // `Energy` rewrites every outer iteration from the face's CURRENT
    // conductance, and `turbulentHeatFluxTemperature` rides
    // `FixedFluxTemperature` with a `refValue` the static arm cannot
    // compute. The entries are parsed ONCE here, by the same helper
    // `thermal_walls` below reads, so the seed and the walls can never
    // disagree about an entry.
    if matches!(
        spec.type_name.as_str(),
        "externalWallHeatFluxTemperature"
            | "turbulentHeatFluxTemperature"
            | "lumpedMassTemperature"
            | "totalFlowRateAdvectiveDiffusive"
    ) {
        let name = spec.type_name.as_str();
        // The three Mixed-kind names are refused unless the caller promised
        // the rewrite - the same opt-in gate `advective` and
        // `pressure_inlet` carry.
        if name != "turbulentHeatFluxTemperature" && !aux.inputs.thermal {
            return Err(thermal_refused(
                name,
                patch,
                field,
                "its triple must be rewritten from the face's current conductance \
                 every outer iteration, and this setup was given \
                 BcInputs::thermal = false, so nothing would",
            ));
        }
        let e = thermal_entry(spec, n, &aux.mag64, patch, field)?;
        let kind = BcKind::from_name(name, field, patch)?;
        // The seed only: the kernels rewrite `(fr, refValue, refGrad)` from
        // the face's current state every outer iteration. A fixed-flux kind
        // carries `q` in `refValue` (the §32.2 kernel divides it by
        // `k_eff`); a mixed kind's `refValue` is what (120.8f) linearises
        // about, seeded at the ambient / the lump's `T_m^0` / `T_in`.
        let rv = match e.mode {
            ThermalMode::Coefficient => e.ta,
            ThermalMode::Flux | ThermalMode::Power if kind == BcKind::FixedFluxTemperature => e.q_in,
            ThermalMode::Flux | ThermalMode::Power => 0.0,
            ThermalMode::Lump => e.t0,
            ThermalMode::Danckwerts => e.t_in,
        };
        for i in 0..n {
            out.kind[at + i] = kind as Label;
            out.fr[at + i] = 0.0;
            out.ref_value[at + i] = rv as Scalar;
            out.ref_grad[at + i] = 0.0;
            out.value[at + i] = internal[i];
        }
        return Ok(());
    }

    // SPEC-LIT 120.9: the three scalar Richards & Hoxey profiles, before the
    // static arms for the same reason as 120.5's - `from_name` maps them to
    // `FixedValue`, whose static arm would take the `value` entry instead
    // of the profile. Each face's value is computed once, in f64 from the
    // world face centre, and rounded once.
    if matches!(
        spec.type_name.as_str(),
        "atmBoundaryLayerInletK" | "atmBoundaryLayerInletEpsilon" | "atmBoundaryLayerInletOmega"
    ) {
        let name = spec.type_name.as_str();
        let e = atm_entry(spec, name, n, patch, field, f1)?;
        let kind = BcKind::from_name(name, field, patch)?;
        for i in 0..n {
            let (_, k, eps, omega) = atm_face(&e, aux, i);
            let rv = match name {
                "atmBoundaryLayerInletK" => k,
                "atmBoundaryLayerInletEpsilon" => eps,
                _ => omega,
            } as Scalar;
            out.kind[at + i] = kind as Label;
            out.fr[at + i] = 1.0;
            out.ref_value[at + i] = rv;
            out.ref_grad[at + i] = 0.0;
            out.value[at + i] = rv;
        }
        return Ok(());
    }

    let kind = BcKind::from_name(&spec.type_name, field, patch)?;

    let value = spread(&spec.value, n, 0.0, "value", patch)?;
    let grad = spread(&spec.gradient, n, 0.0, "gradient", patch)?;
    let rvalue = spread(&spec.ref_value, n, 0.0, "refValue", patch)?;
    let rgrad = spread(&spec.ref_gradient, n, 0.0, "refGradient", patch)?;
    let inlet = spread(&spec.inlet_value, n, 0.0, "inletValue", patch)?;
    let vfrac = spread(&spec.value_fraction, n, 1.0, "valueFraction", patch)?;

    // SPEC-LIT 120.4, (120.4a): the value `outletInlet` fixes the face at where the
    // flow leaves. Required - read and written back exactly as `inletValue`
    // is - and a missing one is an error naming the key, not a zero.
    let outlet = match kind {
        BcKind::OutletInlet => {
            if spec.outlet_value.is_empty() {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!(
                        "{field}: boundaryField/{patch}/outletValue: \
                         `outletInlet` needs an `outletValue` entry and the \
                         patch has none (SPEC-LIT 120.4)"
                    ),
                });
            }
            spread(&spec.outlet_value, n, 0.0, "outletValue", patch)?
        }
        _ => Vec::new(),
    };

    // The entries only one condition each knows about. Read here, once per
    // patch, so that a missing or unreadable one is reported against the
    // condition that wanted it (SPEC-LIT 13.4) rather than defaulted.
    let intensity = match kind {
        BcKind::TurbulentIntensityKineticEnergyInlet => Some(spec.required_number(
            "turbulentIntensity",
            patch,
            "turbulentIntensityKineticEnergyInlet",
        )?),
        _ => None,
    };
    let mixing_length = match kind {
        BcKind::TurbulentMixingLengthDissipationRateInlet
        | BcKind::TurbulentMixingLengthFrequencyInlet => {
            let l = spec.required_number("mixingLength", patch, &spec.type_name)?;
            if !(l > 0.0) {
                return Err(Error::Field {
                    field: patch.to_string(),
                    msg: format!("{}: mixingLength must be positive, not {l}", spec.type_name),
                });
            }
            Some(l)
        }
        _ => None,
    };
    let p0 = match kind {
        BcKind::TotalPressure => Some(spec.required_number("p0", patch, "totalPressure")?),
        _ => None,
    };
    // SPEC-LIT §32.2: the fixed wall heat flux, read once here so a missing
    // or unreadable `q` is reported against the condition that wanted it
    // (§13.4), same convention as `p0`/`turbulentIntensity` above.
    let q_flux = match kind {
        BcKind::FixedFluxTemperature => {
            Some(spec.required_number("q", patch, "fixedFluxTemperature")?)
        }
        _ => None,
    };
    // SPEC-LIT 39.3: the contact angle, read here on the same convention -
    // a missing or unreadable `theta0` is reported against the condition that
    // wanted it. `cos_deg` is what maps ninety degrees to EXACTLY zero, which
    // is the whole of 39.2's trap: cos(pi/2) is 6.1e-17 and would move every
    // recorded VOF measurement for a case that asked for nothing.
    let cos_theta0 = match kind {
        BcKind::ContactAngle => Some(crate::contact_angle::cos_deg(
            spec.required_number("theta0", patch, &spec.type_name)?,
        )),
        _ => None,
    };

    let cmu = aux.inputs.cmu();

    for i in 0..n {
        let (fr, rv, rg) = match kind {
            BcKind::FixedValue => (1.0, value[i], 0.0),
            BcKind::FixedGradient => (0.0, 0.0, grad[i]),
            BcKind::Mixed => (vfrac[i], rvalue[i], rgrad[i]),

            // The fraction is rewritten every iteration from the face flux
            // (inflow -> Dirichlet at inletValue, outflow -> zeroGradient).
            // Seeding it as inflow is the safe start: it holds a sensible
            // value on the first assembly, before any flux exists.
            BcKind::InletOutlet => (1.0, inlet[i], 0.0),

            // SPEC-LIT 120.4, (120.4a): the REVERSE switch. Seeded fr = 0 -
            // zero-gradient until a flux exists - and rewritten every
            // iteration by `update_inlet_outlet` under (120.4a)'s strict
            // `phi_b > 0`, exactly where `inletOutlet` is refreshed.
            BcKind::OutletInlet => (0.0, outlet[i], 0.0),

            // SPEC-LIT 120.4, (120.4b)-(120.4d): the Robin outlet, seeded zero-gradient
            // like every condition whose triple a kernel rewrites before the
            // first assembly. Only where the caller promises to run
            // `field::advective` every step; no driver sets the opt-in yet,
            // so every driver refuses the name today and the condition is
            // reached through the API.
            BcKind::Advective if aux.inputs.advective => (0.0, 0.0, 0.0),
            BcKind::Advective => {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!(
                        "{field}: boundaryField/{patch}: `advective` is \
                         refused - its triple must be rewritten every time \
                         step through field::advective, and this setup was \
                         given BcInputs::advective = false, so nothing would \
                         (SPEC-LIT 120.4)"
                    ),
                });
            }

            // k = 3/2 (I |U|)^2 - the definition of the turbulence intensity
            // I as the ratio of the r.m.s. velocity fluctuation to the mean,
            // with the three components equal (Launder & Spalding 1974).
            // Flux-switched, exactly as inletOutlet is.
            BcKind::TurbulentIntensityKineticEnergyInlet => {
                let i_t = intensity.unwrap_or(0.0);
                let mag_u = aux
                    .u(i, patch, "turbulentIntensityKineticEnergyInlet")?
                    .mag();
                let iu = i_t * mag_u;
                (1.0, 1.5 * iu * iu, 0.0)
            }

            // epsilon = C_mu^{3/4} k^{3/2}/L: the equilibrium dissipation of
            // an eddy of size L carrying energy k (Launder & Spalding 1974).
            BcKind::TurbulentMixingLengthDissipationRateInlet => {
                let l = mixing_length.unwrap_or(1.0);
                let kb = aux
                    .k(i, patch, "turbulentMixingLengthDissipationRateInlet")?
                    .max(0.0);
                (1.0, cmu.powf(0.75) * kb * kb.sqrt() / l, 0.0)
            }

            // omega = epsilon/(C_mu k) applied to the same relation, i.e.
            // k^{1/2}/(C_mu^{1/4} L) (Wilcox).
            BcKind::TurbulentMixingLengthFrequencyInlet => {
                let l = mixing_length.unwrap_or(1.0);
                let kb = aux
                    .k(i, patch, "turbulentMixingLengthFrequencyInlet")?
                    .max(0.0);
                (1.0, kb.sqrt() / (cmu.powf(0.25) * l), 0.0)
            }

            // A fixed-gradient pressure: the surface-normal gradient is
            // whatever makes the boundary flux come out as prescribed. On a
            // wall with no body force that gradient is zero, which is the
            // `gradient` entry's default and the case this condition exists
            // for; a body-force case supplies the gradient explicitly.
            BcKind::FixedFluxPressure => (0.0, 0.0, grad[i]),

            // Kinematic total pressure: p0 = p + |U|^2/2 where the flow comes
            // in, and p = p0 where it leaves carrying its kinetic energy with
            // it. Bernoulli, evaluated from the initial velocity - see the
            // module header on when the derived conditions are evaluated.
            BcKind::TotalPressure => {
                let p_total = p0.unwrap_or(0.0);
                if aux.is_inflow(i) {
                    let mag = aux.u(i, patch, "totalPressure")?.mag();
                    (1.0, p_total - 0.5 * mag * mag, 0.0)
                } else {
                    (1.0, p_total, 0.0)
                }
            }

            // Written by a model, not solved for. Seed with whatever the file
            // carried so a restart is continuous.
            BcKind::Calculated => (
                1.0,
                if spec.value.is_empty() {
                    internal[i]
                } else {
                    value[i]
                },
                0.0,
            ),

            // Wall functions rewrite the triple themselves once y+ is known.
            // Until then they behave as the condition they degenerate to:
            // nut and k are zeroGradient-like, epsilon and omega are fixed at
            // the wall-adjacent cell, which the wall-function kernel sets.
            // The rough nut variants degenerate the same way - Ks/Cs only
            // matter once the wall-function kernel runs (SPEC-LIT 15.3/29.2).
            // SPEC-LIT 30.1: the LES wall model degenerates the same way -
            // Werner-Wengle rewrites nu_t,w itself once the wall-parallel
            // cell-average speed is known.
            BcKind::NutkWallFunction
            | BcKind::NutUWallFunction
            | BcKind::NutkRoughWallFunction
            | BcKind::NutURoughWallFunction
            | BcKind::NutkAtmRoughWallFunction
            | BcKind::NutUBlendedWallFunction
            | BcKind::WernerWengleWallFunction
            | BcKind::EpsilonWallFunction
            | BcKind::OmegaWallFunction => (
                1.0,
                if spec.value.is_empty() {
                    internal[i]
                } else {
                    value[i]
                },
                0.0,
            ),

            // SPEC-LIT 15.2: nu_t,w = 0, and that is the whole model. Pinned
            // here as well as in `turbNutBoundary`, so a nut field that never
            // reaches a turbulence model still reads zero at the wall.
            BcKind::NutLowReWallFunction => (1.0, 0.0, 0.0),

            // SPEC-LIT §33.2: homogeneous Dirichlet, `k = 0` at the wall -
            // no-slip means no velocity fluctuation either. This used to be
            // grouped with `kqRWallFunction`'s zeroGradient below, which was
            // right for a model that pinned nothing here and wrong the
            // moment one existed that does (`LaunderSharmaKE`, SPEC-LIT §33).
            BcKind::KLowReWallFunction => (1.0, 0.0, 0.0),

            BcKind::KqRWallFunction | BcKind::ZeroGradient => (0.0, 0.0, 0.0),

            // SPEC-LIT 29.3: the Jayatilleke thermal wall function rewrites
            // the triple itself once u_tau and y+ are known - see
            // `EnergyWallData::update` in `src/energy.rs`. Until then it
            // behaves as a plain fixedValue at the wall temperature `T_w` the
            // file's `value` entry supplied, the same "degenerate until the
            // kernel runs" convention the block above uses.
            BcKind::ThermalWallFunction => (
                1.0,
                if spec.value.is_empty() {
                    internal[i]
                } else {
                    value[i]
                },
                0.0,
            ),

            // SPEC-LIT §32.2: a fixed wall heat flux. `fr = 0` from the
            // start (this is a genuine Neumann condition, not a degenerate
            // Dirichlet placeholder like the wall functions above) with `q`
            // held in `ref_value` - `crate::energy::Energy::update_fixed_flux`
            // reads it back every outer iteration and never rewrites it, the
            // same "survives being read again" convention `ThermalWallFunction`
            // uses for `T_w`. The seed `ref_grad` is never used: that method
            // runs before the very first assembly, exactly like every wall
            // function above.
            BcKind::FixedFluxTemperature => (0.0, q_flux.unwrap_or(0.0), 0.0),

            // SPEC-LIT 39.3. Fixed-gradient, with `cos(theta0)` parked in the
            // slot the triple does not otherwise read - the same trick
            // `fixedFluxTemperature` above plays with `q`. `ref_grad` starts
            // at ZERO, i.e. zero-gradient, i.e. exactly the condition a wall
            // carried before 39; `vofAlphaContactAngleGrad` rewrites it every
            // outer iteration once `grad(alpha)` exists to build it from.
            BcKind::ContactAngle => (0.0, cos_theta0.unwrap_or(0.0), 0.0),

            // SPEC-LIT 47.9: the conjugate interface. Seeded ADIABATIC -
            // `fr = 0`, `refGrad = 0` - not as a degenerate Dirichlet, because
            // there is nothing sensible to be Dirichlet AT until the other
            // region's temperature exists. `ConjugateInterfaces::update`
            // rewrites all three numbers from the series conductance before
            // the first assembly, the same "degenerate until the kernel can
            // run" convention `fixedFluxTemperature` and every wall function
            // above use; and if a case marks a face `coupledTemperature` and
            // never builds a thermal mesh for it, adiabatic is the honest
            // answer rather than a silent fixed value.
            BcKind::CoupledTemperature => (0.0, 0.0, 0.0),

            // SPEC-LIT 50.8: the surface-to-surface radiating wall. Seeded
            // ADIABATIC for the same reason the conjugate interface above is:
            // there is nothing sensible to be Dirichlet at until the
            // irradiation exists, and `S2s::update` rewrites all three
            // numbers from (S50.12) before the first assembly. If a case
            // marks a face `greyDiffusiveRadiationViewFactor` and never
            // builds an enclosure for it, adiabatic is the honest answer
            // rather than a silent fixed value.
            BcKind::S2sWall => (0.0, 0.0, 0.0),

            // SPEC-LIT 52.4/53.3: the fan patch and the plenum-side porous
            // jump, seeded as a FIXED VALUE at zero - and unlike the three
            // conditions above, that is not a convenience.
            //
            // Both conditions have `fr = 1/(1 + beta)` with `beta >= 0`, so
            // `fr` is in `(0, 1]` for EVERY finite curve slope and every
            // finite resistance: a fan patch always PINS THE PRESSURE LEVEL.
            // `Simple::initialise` decides whether the Poisson operator is
            // singular by reading `fr` (`pressure_has_a_dirichlet`), and it
            // does that BEFORE `crate::fan::FlowDevices::update` has run, so
            // a zero seed would tell it the problem is unpinned. It would
            // then pin a reference cell as well, and `fix_pressure_level`
            // would subtract that cell's value after every solve - fighting
            // the absolute pressure the fan curve is trying to impose. The
            // symptom is a diverging outer iteration, and it is what a first
            // draft of `ofgpu-datacentre` did.
            //
            // `fr = 1` at `refValue = 0` is also the physically right seed:
            // S52.4 shows a fan at `S = 0` IS a `fixedValue`, so the seed is
            // the shut-off point of whatever curve the patch turns out to
            // carry. `crate::fan` overwrites all three numbers with the real
            // ones before the first assembly.
            BcKind::FanPressure | BcKind::PorousJumpPressure => (1.0, 0.0, 0.0),

            // Vector-only conditions on a scalar field. Naming one is a
            // mistake in the case, not something to guess at. The wall and
            // slip family of SPEC-LIT 120.3 is refused by NAME above - two
            // of its names map to `FixedValue` and would slip past this arm -
            // so this arm only keeps the match total.
            BcKind::PressureInletOutletVelocity
            | BcKind::PressureInletVelocity
            | BcKind::PressureInletUniformVelocity
            | BcKind::PressureDirectedInletVelocity
            | BcKind::PressureDirectedInletOutletVelocity
            | BcKind::PressureInletOutletParSlipVelocity
            | BcKind::MovingWallVelocity
            | BcKind::FlowRateInletVelocity
            | BcKind::DirectionMixed => {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!(
                        "{patch}: `{}` is a vector condition and {field} is a scalar field",
                        spec.type_name
                    ),
                })
            }

            // SPEC-LIT 120.6: the Outlets II kinds never reach the static
            // arms - the name check above intercepts them (with its
            // BcInputs::patch_means gate, which refuses where the caller did
            // not opt in). This arm only keeps the match total.
            BcKind::FixedMean
            | BcKind::FixedMeanOutletInlet
            | BcKind::FixedFluxExtrapolatedPressure
            | BcKind::OutletMappedUniformInlet
            | BcKind::MatchedFlowRateOutletVelocity => {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!(
                        "{patch}: `{}` reached the static arms without its seed \
                         (SPEC-LIT 120.6)",
                        spec.type_name
                    ),
                })
            }

            // SPEC-LIT 119.2: `type wedge` belongs on a patch the MESH
            // types `wedge`, where topology_override has already forced the
            // kind before this arm - so reaching it here means a field file
            // wrote `wedge` on some other patch, and that is refused by
            // name rather than read as the symmetry it used to be.
            BcKind::Wedge => {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!(
                        "{patch}: `wedge` is a condition the MESH owns - it \
                         belongs on a patch that constant/polyMesh/boundary \
                         types `wedge`, and this one is not one (SPEC-LIT \
                         119.2)"
                    ),
                })
            }

            // Reached only if the mesh disagreed with the field file about
            // topology, which topology_override already handled above.
            BcKind::Empty | BcKind::Symmetry | BcKind::Cyclic => (0.0, 0.0, 0.0),
        };

        out.kind[at + i] = kind as Label;
        out.fr[at + i] = fr;
        out.ref_value[at + i] = rv;
        out.ref_grad[at + i] = rg;
        // psi_b at Delta -> the internal cell value, which is the best guess
        // available before the mesh's delta coefficients are applied.
        out.value[at + i] = fr * rv + (1.0 - fr) * internal[i];
    }

    Ok(())
}

/// Build the host-side boundary triple for a scalar field.
///
/// Every condition that is defined only in terms of the field itself works
/// through this; the ones defined in terms of `U` or `k` need
/// [`scalar_boundary_with`].
pub fn scalar_boundary(
    raw: &RawScalarField,
    m: &HostMesh,
    internal: &[Scalar],
) -> Result<BoundaryTriple<Scalar>> {
    scalar_boundary_with(raw, m, internal, BcInputs::default())
}

/// [`scalar_boundary`], told what else the case has loaded.
pub fn scalar_boundary_with(
    raw: &RawScalarField,
    m: &HostMesh,
    internal: &[Scalar],
    inputs: BcInputs,
) -> Result<BoundaryTriple<Scalar>> {
    let mut out = BoundaryTriple::new(m.n_boundary_faces);
    // No `F1Setup`: a time-varying Function1 is refused here, by name
    // (SPEC-LIT 120.1 - the pre-existing entry points run constants only).
    let mut timed = Vec::new();
    let mut pending = Vec::new();

    for p in &m.patches {
        // The wall-adjacent cell value for each face of this patch.
        let cells: Vec<Scalar> = (0..p.size)
            .map(|i| {
                let c = m.b_face_cells[p.start + i] as usize;
                internal.get(c).copied().unwrap_or(0.0)
            })
            .collect();

        let aux = PatchAux::build(m, p, inputs);

        scalar_patch(
            raw.spec(&p.name)?,
            p.size,
            &p.name,
            &raw.name,
            p.kind,
            &cells,
            &aux,
            &mut out,
            p.start,
            None,
            &mut timed,
            &mut pending,
        )?;
    }

    // SPEC-LIT 120.6: resolve each rule's `outletPatch`/`inletPatch` against
    // the mesh now that the loop has seeded every patch - a rule may name a
    // patch either side of its own.
    for p in pending {
        out.mean_rules.push(resolve_mean_rule(p, m, &raw.name)?);
    }
    // SPEC-LIT 120.10: the mapped patches' sampled cells and seed values.
    resolve_mapped_scalar(&mut out, m, internal, &raw.name)?;
    // SPEC-LIT 120.2: the cyclic pairs' jump arrays.
    resolve_cyclic_jumps(&mut out, m, raw, &inputs, None, &mut timed)?;

    Ok(out)
}

/// [`scalar_boundary_with`], for a run whose Function1 conditions advance
/// with the clock (SPEC-LIT 120.1): every time-varying patch is evaluated at
/// `t_start` for the initial triple, and its `TimedPatch` comes back for the
/// driver to upload and apply after each `F1Clock::advance`.
pub fn scalar_boundary_timed(
    raw: &RawScalarField,
    m: &HostMesh,
    internal: &[Scalar],
    inputs: BcInputs,
    f1: &F1Setup,
) -> Result<(BoundaryTriple<Scalar>, Vec<TimedPatch>)> {
    let mut out = BoundaryTriple::new(m.n_boundary_faces);
    let mut timed = Vec::new();
    let mut pending = Vec::new();

    for p in &m.patches {
        let cells: Vec<Scalar> = (0..p.size)
            .map(|i| {
                let c = m.b_face_cells[p.start + i] as usize;
                internal.get(c).copied().unwrap_or(0.0)
            })
            .collect();

        let aux = PatchAux::build(m, p, inputs);

        scalar_patch(
            raw.spec(&p.name)?,
            p.size,
            &p.name,
            &raw.name,
            p.kind,
            &cells,
            &aux,
            &mut out,
            p.start,
            Some(f1),
            &mut timed,
            &mut pending,
        )?;
    }

    // SPEC-LIT 120.6: resolve each rule's source patch name after the loop,
    // as `scalar_boundary_with` does.
    for p in pending {
        out.mean_rules.push(resolve_mean_rule(p, m, &raw.name)?);
    }
    // SPEC-LIT 120.10: the mapped patches' sampled cells and seed values.
    resolve_mapped_scalar(&mut out, m, internal, &raw.name)?;
    // SPEC-LIT 120.2: the cyclic pairs' jump arrays, a uniformJump's on the
    // clock.
    resolve_cyclic_jumps(&mut out, m, raw, &inputs, Some(f1), &mut timed)?;

    Ok((out, timed))
}

/// Read a parsed scalar field onto the device.
pub fn upload_scalar(
    gpu: &Gpu,
    g: &GpuMesh,
    m: &HostMesh,
    raw: &RawScalarField,
) -> Result<GpuScalarField> {
    let internal = crate::io::fields::expand_scalars(&raw.internal, m.n_cells, &raw.name)?;
    let b = scalar_boundary(raw, m, &internal)?;
    // SPEC-LIT 120.2: before the literal moves the rules out of `b`.
    let cyclic_jump = upload_cyclic_jump(gpu, b.has_jump, &b.jump_rules)?;

    Ok(GpuScalarField {
        name: raw.name.clone(),
        n_cells: g.n_cells,
        n_boundary_faces: g.n_boundary_faces,
        f: gpu.upload(&internal)?,
        f0: gpu.upload(&internal)?,
        // Both old levels start on the initial field; leaving psi^{n-2} at
        // zero would make the first BDF2 step differentiate a discontinuity
        // that never happened.
        f00: gpu.upload(&internal)?,
        bf: gpu.upload(&b.value)?,
        fr: gpu.upload(&b.fr)?,
        ref_value: gpu.upload(&b.ref_value)?,
        ref_grad: gpu.upload(&b.ref_grad)?,
        bc_kind: gpu.upload(&b.kind)?,
        mean_rules: b.mean_rules,
        mapped: crate::field::mapped::upload_mapped(gpu, b.mapped_rules)?,
        turbulent: crate::field::mapped::upload_turbulent(gpu, b.turbulent_rules)?,
        jump: gpu.upload(&b.jump)?,
        cyclic_jump,
        vof_rules: b.vof_rules,
    })
}

/// Bring a device scalar field back into a writable case field.
///
/// The patch *types* come from `template`, not from `bc_kind`: the case file
/// says `nutkWallFunction`, and writing back the word `calculated` because
/// that is how the kernel treats it would quietly change the case. Only the
/// numbers are taken from the device.
pub fn download_scalar(
    gpu: &Gpu,
    g: &GpuMesh,
    f: &GpuScalarField,
    template: &RawScalarField,
) -> Result<RawScalarField> {
    let internal = gpu.download(&f.f)?;
    let bvals = gpu.download(&f.bf)?;

    // Resolved per patch, so a case written with a `".*"` pattern comes back
    // out as one explicit entry per patch rather than as a pattern nothing
    // filled in.
    let mut boundary: BTreeMap<String, PatchFieldSpec> = BTreeMap::new();
    for p in &g.patches {
        let mut spec = template
            .spec(&p.name)?
            .cloned()
            .unwrap_or_else(|| PatchFieldSpec {
                type_name: "calculated".to_string(),
                ..Default::default()
            });
        spec.value = bvals[p.start..p.start + p.size].to_vec();
        spec.value_v.clear();
        boundary.insert(p.name.clone(), spec);
    }

    Ok(RawScalarField {
        name: f.name.clone(),
        dimensions: template.dimensions.clone(),
        internal,
        boundary,
        boundary_patterns: Vec::new(),
    })
}

// ==========================================================================
//  Vector fields
// ==========================================================================

/// `n` face values out of a flattened `n * 3` host array (SPEC-LIT 120.1).
fn to_vec3s(flat: &[Scalar]) -> Vec<Vec3> {
    flat.chunks_exact(3)
        .map(|c| Vec3::new(c[0], c[1], c[2]))
        .collect()
}

/// `flowRateInletVelocity`'s rate, a scalar Function1 (n_c 1) naming itself
/// `volumetricFlowRate`, else `massFlowRate` (SPEC-LIT 120.1): a constant
/// feeds the existing arm, bitwise today's condition, and a time-varying one
/// scales the per-face weights `w = -n_f/A`.
#[allow(clippy::too_many_arguments)]
fn f1_flow_rate_seed(
    spec: &PatchFieldSpec,
    n: usize,
    patch: &str,
    field: &str,
    aux: &PatchAux,
    f1: Option<&F1Setup>,
    timed: &mut Vec<TimedPatch>,
) -> Result<Option<F1Seed<Vec3>>> {
    let base = format!("{field}: boundaryField/{patch}");
    let entries = crate::function1::patch_entries(spec, &base)?;
    let key = if entries.keys().any(|k| k.starts_with("volumetricFlowRate")) {
        "volumetricFlowRate"
    } else {
        "massFlowRate"
    };
    let setting = format!("{base}/{key}");
    let f = F1::parse(&entries, key, 1, &setting, f1.and_then(|s| s.case_dir))?.ok_or_else(
        || {
            Error::Field {
                field: field.to_string(),
                msg: format!(
                    "{setting}: flowRateInletVelocity needs a `volumetricFlowRate` or \
                     `massFlowRate` entry and the patch has none"
                ),
            }
        },
    )?;
    if !(aux.total_area > 0.0) {
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!("flowRateInletVelocity on {patch}: the patch has zero area"),
        });
    }

    if f.is_constant() {
        // The existing arm's expression, bitwise (SPEC-LIT 120.1).
        let q = f.eval(0.0)[0] as Scalar;
        let ref_value = (0..n)
            .map(|i| aux.normal[i] * (-q / aux.total_area))
            .collect();
        return Ok(Some(F1Seed {
            kind: BcKind::FlowRateInletVelocity,
            fr: vec![1.0; n],
            ref_value,
            ref_grad: vec![Vec3::ZERO; n],
        }));
    }

    // Time-varying from here (SPEC-LIT 120.1): the device writes
    // (0 + w_f*F(t)) with w the per-face, per-component -n_f/A.
    let Some(fs) = f1 else {
        return Err(f1_needs_timed(&setting, field, "setup_vector_field_timed"));
    };
    f.check_range(fs.t_start, fs.t_end)?;
    let w: Vec<f64> = (0..n)
        .flat_map(|i| {
            let nrm = aux.normal[i];
            [
                -(nrm.x as f64) / (aux.total_area as f64),
                -(nrm.y as f64) / (aux.total_area as f64),
                -(nrm.z as f64) / (aux.total_area as f64),
            ]
        })
        .collect();
    let tp = TimedPatch {
        patch: patch.to_string(),
        start: aux.at,
        n,
        n_t: 3,
        target: F1Target::RefValue,
        f,
        base: vec![0.0; 3 * n],
        w,
    };
    let values = tp.host_values(fs.t_start);
    timed.push(tp);
    Ok(Some(F1Seed {
        kind: BcKind::FlowRateInletVelocity,
        fr: vec![1.0; n],
        ref_value: to_vec3s(&values),
        ref_grad: vec![Vec3::ZERO; n],
    }))
}

/// The Function1 conditions of SPEC-LIT 120.1 on a vector field: the same
/// resolution as [`f1_seed_scalar`], at the entry's rank 3 - except the flow
/// rate, whose rate is a scalar Function1 (n_c 1) scaling the face normals
/// (see [`f1_flow_rate_seed`]), and except `uniformTotalPressure`, a
/// condition on the PRESSURE that falls through to the scalar-only refusal.
#[allow(clippy::too_many_arguments)]
fn f1_seed_vector(
    spec: &PatchFieldSpec,
    n: usize,
    patch: &str,
    field: &str,
    aux: &PatchAux,
    f1: Option<&F1Setup>,
    timed: &mut Vec<TimedPatch>,
) -> Result<Option<F1Seed<Vec3>>> {
    if spec.type_name == "flowRateInletVelocity" {
        return f1_flow_rate_seed(spec, n, patch, field, aux, f1, timed);
    }
    let (key, kind) = match spec.type_name.as_str() {
        "uniformFixedValue" => ("uniformValue", BcKind::FixedValue),
        "uniformFixedGradient" => ("uniformGradient", BcKind::FixedGradient),
        "uniformInletOutlet" => ("uniformInletValue", BcKind::InletOutlet),
        "fixedProfile" => ("profile", BcKind::FixedValue),
        // SPEC-LIT 120.3: `uniformFixedValue` with the key `U` - the wall's
        // velocity as written, constant anywhere and time-varying through
        // the timed path below.
        "translatingWallVelocity" => ("U", BcKind::FixedValue),
        _ => return Ok(None),
    };
    let setting = format!("{field}: boundaryField/{patch}/{key}");
    let entries = crate::function1::patch_entries(spec, &setting)?;
    let Some(f) = F1::parse(&entries, key, 3, &setting, f1.and_then(|s| s.case_dir))? else {
        // No entry under this key: `uniformGradient` is optional and falls
        // through to the static arm; the other three keys are required.
        if kind == BcKind::FixedGradient {
            return Ok(None);
        }
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!("{setting}: {name} needs a `{key}` entry and the patch has none", name = spec.type_name),
        });
    };

    // `fixedProfile` is never timed: it is a Function1 of a face coordinate,
    // evaluated once here by the host twin (SPEC-LIT 120.1).
    if spec.type_name == "fixedProfile" {
        let s = f1_profile_argument(&entries, n, patch, field, aux)?;
        let lo = s.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        f.check_range(lo, hi)?;
        let ref_value = s
            .iter()
            .map(|&si| {
                let v = f.eval(si);
                Vec3::new(v[0] as Scalar, v[1] as Scalar, v[2] as Scalar)
            })
            .collect();
        return Ok(Some(F1Seed {
            kind,
            fr: vec![1.0; n],
            ref_value,
            ref_grad: vec![Vec3::ZERO; n],
        }));
    }

    if f.is_constant() {
        // The condition is exactly its static twin with the value F(0)
        // (SPEC-LIT 120.1), bitwise, as in [`f1_seed_scalar`].
        let v = f.eval(0.0);
        let v3 = Vec3::new(v[0] as Scalar, v[1] as Scalar, v[2] as Scalar);
        let seed = if kind == BcKind::FixedGradient {
            F1Seed {
                kind,
                fr: vec![0.0; n],
                ref_value: vec![Vec3::ZERO; n],
                ref_grad: vec![v3; n],
            }
        } else {
            F1Seed {
                kind,
                fr: vec![1.0; n],
                ref_value: vec![v3; n],
                ref_grad: vec![Vec3::ZERO; n],
            }
        };
        return Ok(Some(seed));
    }

    // Time-varying from here (SPEC-LIT 120.1): base 0, w 1, at the target
    // the condition fixes.
    let Some(fs) = f1 else {
        return Err(f1_needs_timed(&setting, field, "setup_vector_field_timed"));
    };
    f.check_range(fs.t_start, fs.t_end)?;
    let target = if kind == BcKind::FixedGradient {
        F1Target::RefGrad
    } else {
        F1Target::RefValue
    };
    let tp = TimedPatch {
        patch: patch.to_string(),
        start: aux.at,
        n,
        n_t: 3,
        target,
        f: f.clone(),
        base: vec![0.0; 3 * n],
        w: vec![1.0; 3 * n],
    };
    let values = tp.host_values(fs.t_start);
    timed.push(tp);
    Ok(Some(if target == F1Target::RefGrad {
        F1Seed {
            kind,
            fr: vec![0.0; n],
            ref_value: vec![Vec3::ZERO; n],
            ref_grad: to_vec3s(&values),
        }
    } else {
        F1Seed {
            kind,
            fr: vec![1.0; n],
            ref_value: to_vec3s(&values),
            ref_grad: vec![Vec3::ZERO; n],
        }
    }))
}

/// The seed the wall and slip family of SPEC-LIT 120.3 leaves on a patch:
/// the matrix triple (120.3h) - `fr = f_t = (tr F - n.F.n)/2`, `ref_value =
/// r`, `ref_grad = g` - plus the 12-entry `dm` block `F r g` the boundary
/// kernel evaluates (120.3a) from, and the face value itself as the `value`
/// seed.
struct WallSlipSeed {
    kind: BcKind,
    fr: Vec<Scalar>,
    ref_value: Vec<Vec3>,
    ref_grad: Vec<Vec3>,
    value: Vec<Vec3>,
    dm: Vec<Scalar>,
}

/// One raw `f1_vec3` entry out of a patch's `extra`, or an error naming the
/// key the condition is defined by (SPEC-LIT 120.3's rule for
/// `fixedNormalSlip`'s `fixedValue` and `rotatingWallVelocity`'s
/// `origin`/`axis`).
fn required_vec3(
    spec: &PatchFieldSpec,
    key: &str,
    patch: &str,
    field: &str,
    wanted_by: &str,
) -> Result<Vec3> {
    let setting = format!("{field}: boundaryField/{patch}/{key}");
    let raw = spec.extra.get(key).ok_or_else(|| Error::Field {
        field: field.to_string(),
        msg: format!("{setting}: {wanted_by} needs a `{key}` entry and the patch has none"),
    })?;
    f1_vec3(raw, &setting, key)
}

/// `directionMixed`'s `valueFraction` per face, from the raw text the reader
/// captured (SPEC-LIT 120.3): `uniform (xx xy xz yy yz zz)` or `nonuniform
/// List<symmTensor> N (...)`, six numbers a face, and a wrong count is an
/// error naming both counts. A SCALAR `valueFraction` never reaches here -
/// the reader parks it in `value_fraction`, where the caller reads `F = f I`.
fn symm_tensor_faces(
    raw: &str,
    n: usize,
    patch: &str,
    field: &str,
) -> Result<Vec<[Scalar; 6]>> {
    let setting = format!("{field}: boundaryField/{patch}/valueFraction");
    let mut tz = crate::io::tokenizer::Tokenizer::new(raw, &setting);

    let per_face: Vec<[Scalar; 6]> = if tz.is_word("uniform") {
        tz.next()?;
        tz.expect_punct('(')?;
        vec![[
            tz.expect_num()? as Scalar,
            tz.expect_num()? as Scalar,
            tz.expect_num()? as Scalar,
            tz.expect_num()? as Scalar,
            tz.expect_num()? as Scalar,
            tz.expect_num()? as Scalar,
        ]]
    } else {
        if tz.is_word("nonuniform") {
            tz.next()?;
        }
        // The optional `List<symmTensor>`, then the count.
        if matches!(tz.peek_at(0), Some(crate::io::tokenizer::Tok::Word(_))) {
            tz.next()?;
        }
        let declared = tz.expect_num()?;
        // Every number between here and the list's closing parenthesis; the
        // per-face braces carry no meaning the six-per-face grouping does
        // not, so inner groups are consumed and only the ')' that closes the
        // list ends the sweep.
        let mut flat: Vec<Scalar> = Vec::new();
        let mut depth = 0usize;
        while !tz.done() {
            if tz.is_punct('(') {
                depth += 1;
                tz.next()?;
                continue;
            }
            if tz.is_punct(')') {
                if depth <= 1 {
                    break;
                }
                depth -= 1;
                tz.next()?;
                continue;
            }
            flat.push(tz.expect_num()? as Scalar);
        }
        if flat.len() != 6 * declared as usize {
            return Err(Error::Field {
                field: field.to_string(),
                msg: format!(
                    "{setting}: the list declares {declared} symmTensors and carries {}",
                    flat.len() / 6
                ),
            });
        }
        let mut out = Vec::with_capacity(n);
        for t in flat.chunks_exact(6) {
            out.push([t[0], t[1], t[2], t[3], t[4], t[5]]);
        }
        tz.expect_punct(')')?;
        out
    };
    spread(&per_face, n, [0.0; 6], "valueFraction", patch)
}

/// The f64 normal of `(120.3c)`/`(120.3f)`, cast into `Scalar` where the
/// `dm` block is built (SPEC-LIT 120.3).
fn n3(d: DVec3) -> Vec3 {
    Vec3::new(d.x as Scalar, d.y as Scalar, d.z as Scalar)
}

/// Pack a DirectionMixed seed: the matrix triple (120.3h) - `fr = f_t =
/// (tr F - n.F.n)/2` with `n` the f64 unit normal cast once, `ref_value` =
/// `r`, `ref_grad` = `g` straight out of the `dm` block - and the face
/// value (120.3a) evaluated at the wall-adjacent cell value as the `value`
/// seed (SPEC-LIT 120.3).
fn finished_direction_mixed(
    n: usize,
    aux: &PatchAux,
    internal: &[Vec3],
    dm: Vec<Scalar>,
) -> WallSlipSeed {
    let mut fr = vec![0.0; n];
    let mut ref_value = vec![Vec3::ZERO; n];
    let mut ref_grad = vec![Vec3::ZERO; n];
    let mut value = vec![Vec3::ZERO; n];
    for i in 0..n {
        let d = &dm[12 * i..12 * i + 12];
        let nn = n3(aux.normal64[i]);
        let nfn = nn.x * (d[0] * nn.x + d[1] * nn.y + d[2] * nn.z)
            + nn.y * (d[1] * nn.x + d[3] * nn.y + d[4] * nn.z)
            + nn.z * (d[2] * nn.x + d[4] * nn.y + d[5] * nn.z);
        fr[i] = (d[0] + d[3] + d[5] - nfn) / 2.0;
        ref_value[i] = Vec3::new(d[6], d[7], d[8]);
        ref_grad[i] = Vec3::new(d[9], d[10], d[11]);
        value[i] =
            crate::field::direction_mixed_value(d, internal[i], aux.delta_b[i]);
    }
    WallSlipSeed {
        kind: BcKind::DirectionMixed,
        fr,
        ref_value,
        ref_grad,
        value,
        dm,
    }
}

/// `surfaceNormalFixedValue`'s SCALAR `refValue` per face, from the raw
/// text the reader captured (SPEC-LIT 120.5): `uniform <number>` or
/// `nonuniform List<scalar> N (...)`, one number a face; a `uniform` spreads
/// over the patch, a list whose count is not the patch's face count is an
/// error naming both.
fn scalar_ref_value_faces(raw: &str, n: usize, patch: &str, field: &str) -> Result<Vec<Scalar>> {
    scalar_entry_faces(raw, "refValue", n, patch, field)
}

/// SPEC-LIT 120.9's per-face scalar entries (`z0`, `zGround`): a bare
/// `<number>` spreads over the patch, as OpenFOAM's own examples write `z0`,
/// and anything else is read by [`scalar_entry_faces`].
fn atm_faces(raw: &str, key: &str, n: usize, patch: &str, field: &str) -> Result<Vec<Scalar>> {
    if let Ok(v) = raw.trim().parse::<f64>() {
        return Ok(vec![v as Scalar; n]);
    }
    scalar_entry_faces(raw, key, n, patch, field)
}

/// [`scalar_ref_value_faces`]'s reader for any per-face SCALAR entry `key`
/// (SPEC-LIT 120.5, 120.9): `uniform <number>` or `nonuniform List<scalar>
/// N (...)`, one number a face.
fn scalar_entry_faces(
    raw: &str,
    key: &str,
    n: usize,
    patch: &str,
    field: &str,
) -> Result<Vec<Scalar>> {
    let setting = format!("{field}: boundaryField/{patch}/{key}");
    let mut tz = crate::io::tokenizer::Tokenizer::new(raw, &setting);
    if tz.is_word("uniform") {
        tz.next()?;
        let u = tz.expect_num()? as Scalar;
        return Ok(vec![u; n]);
    }
    if tz.is_word("nonuniform") {
        tz.next()?;
    }
    // The optional `List<scalar>`, then the count.
    if matches!(tz.peek_at(0), Some(crate::io::tokenizer::Tok::Word(_))) {
        tz.next()?;
    }
    let declared = tz.expect_num()?;
    let mut flat: Vec<Scalar> = Vec::new();
    while !tz.done() {
        if tz.is_punct('(') || tz.is_punct(')') {
            tz.next()?;
            continue;
        }
        flat.push(tz.expect_num()? as Scalar);
    }
    if flat.len() != declared as usize || flat.len() != n {
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!(
                "{setting}: the list declares {declared} scalars and carries {}, \
                 the patch has {n} faces",
                flat.len()
            ),
        });
    }
    Ok(flat)
}

/// `pressureDirectedInletVelocity`'s `inletDirection` per face, from the raw
/// text the reader captured (SPEC-LIT 120.5): `uniform (dx dy dz)` or
/// `nonuniform List<vector> N ( (dx dy dz) ... )`. Held in f64 - the
/// normalisation runs on these numbers, and the rounded result is what the
/// `dm` block carries.
fn inlet_direction_faces(raw: &str, n: usize, patch: &str, field: &str) -> Result<Vec<DVec3>> {
    vector_entry_faces(raw, "inletDirection", "direction", n, patch, field)
}

/// Any per-face VECTOR entry `key` (SPEC-LIT 120.5's `inletDirection`,
/// 120.10's `referenceField`): `uniform (x y z)` or `nonuniform
/// List<vector> N ( (x y z) ... )`, held in f64; `noun` names one vector in
/// the errors.
fn vector_entry_faces(
    raw: &str,
    key: &str,
    noun: &str,
    n: usize,
    patch: &str,
    field: &str,
) -> Result<Vec<DVec3>> {
    let setting = format!("{field}: boundaryField/{patch}/{key}");
    let mut tz = crate::io::tokenizer::Tokenizer::new(raw, &setting);
    let mut flat: Vec<DVec3> = Vec::new();
    if tz.is_word("nonuniform") {
        tz.next()?;
    }
    // The optional `List<vector>`, then the count - absent on `uniform`.
    if matches!(tz.peek_at(0), Some(crate::io::tokenizer::Tok::Word(_))) {
        tz.next()?;
    }
    let declared: f64 = if tz.done() || tz.is_punct('(') {
        1.0
    } else {
        tz.expect_num()?
    };
    while !tz.done() {
        if tz.is_punct('(') {
            tz.next()?;
            flat.push(DVec3::new(
                tz.expect_num()?,
                tz.expect_num()?,
                tz.expect_num()?,
            ));
            tz.expect_punct(')')?;
            continue;
        }
        if tz.is_punct(')') {
            break;
        }
        return tz.err(format!("expected a (x y z) {noun}"));
    }
    if flat.len() != declared as usize {
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!(
                "{setting}: the list declares {declared} {noun}s and carries {}",
                flat.len()
            ),
        });
    }
    match flat.len() {
        1 => Ok(vec![flat[0]; n]),
        k if k == n => Ok(flat),
        k => Err(Error::Field {
            field: field.to_string(),
            msg: format!("{setting}: {k} {noun}s but the patch has {n} faces"),
        }),
    }
}

/// One CONSTANT scalar input of a velocity-inlet profile, read as
/// `rotatingWallVelocity` reads `omega` (SPEC-LIT 120.3). A time-varying
/// Function1 is refused by name (SPEC-LIT 120.5): no driver runs the timed
/// path for these names, so a seeded one would silently freeze at its first
/// value.
fn inlet_scalar(
    entries: &BTreeMap<String, String>,
    key: &str,
    base: &str,
    field: &str,
    f1: Option<&F1Setup>,
) -> Result<f64> {
    let setting = format!("{base}/{key}");
    let Some(f) = F1::parse(entries, key, 1, &setting, f1.and_then(|s| s.case_dir))? else {
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!(
                "{setting}: the condition needs a `{key}` entry and the patch has none"
            ),
        });
    };
    if !f.is_constant() {
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!(
                "{setting}: a time-varying `{key}` is refused on the velocity-inlet \
                 family - no driver runs the timed path for these names \
                 (SPEC-LIT 120.5)"
            ),
        });
    }
    Ok(f.eval(0.0)[0])
}

/// The seed the velocity-inlet family returns: `fr = 1` at the computed face
/// value, zero gradient, and the `dm` block the caller packed.
/// One Outlets II patch whose source patch is still a NAME (SPEC-LIT 120.6):
/// the per-patch seeds parse the entries and park one of these; the
/// boundary builders resolve `outletPatch`/`inletPatch` against the mesh
/// after the patch loop, so a rule may name a patch the loop has not
/// reached yet. `target` holds the scalar reading in `.x`.
struct PendingMean {
    kind: BcKind,
    patch: String,
    start: usize,
    size: usize,
    src: Option<String>,
    target: Vec3,
    fraction: Scalar,
}

/// One CONSTANT number of an Outlets II condition (SPEC-LIT 120.6), read
/// through `F1::parse` as `inlet_scalar` reads the velocity-inlet profiles:
/// a time-varying entry is refused by name, because no driver runs the
/// timed path for these names. `required` decides whether a missing entry
/// is an error naming the key or the caller's default.
fn mean_number(
    entries: &BTreeMap<String, String>,
    key: &str,
    base: &str,
    field: &str,
    required: bool,
    default: f64,
) -> Result<f64> {
    let setting = format!("{base}/{key}");
    let Some(f) = F1::parse(entries, key, 1, &setting, None)? else {
        if required {
            return Err(Error::Field {
                field: field.to_string(),
                msg: format!(
                    "{setting}: the condition needs a `{key}` entry and the \
                     patch has none (SPEC-LIT 120.6)"
                ),
            });
        }
        return Ok(default);
    };
    if !f.is_constant() {
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!(
                "{setting}: a time-varying `{key}` is refused on the Outlets \
                 II family - no driver runs the timed path for these names \
                 (SPEC-LIT 120.6)"
            ),
        });
    }
    Ok(f.eval(0.0)[0])
}

/// The patch NAME an `outletMappedUniformInlet` or
/// `matchedFlowRateOutletVelocity` entry points at - required, by name.
fn mean_patch_name(
    entries: &BTreeMap<String, String>,
    key: &str,
    base: &str,
    field: &str,
) -> Result<String> {
    entries.get(key).map(|t| t.trim().to_string()).ok_or_else(
        || Error::Field {
            field: field.to_string(),
            msg: format!(
                "{base}/{key}: the condition needs a `{key}` entry and the \
                 patch has none (SPEC-LIT 120.6)"
            ),
        },
    )
}

/// SPEC-LIT 120.6: resolve one pending rule's source patch name against the
/// mesh - its face range in the flattened boundary - refused by name when
/// there is no such patch and when the patch names itself.
fn resolve_mean_rule(
    p: PendingMean,
    m: &HostMesh,
    field: &str,
) -> Result<PatchMeanRule> {
    let rule = PatchMeanRule {
        kind: p.kind,
        start: p.start,
        size: p.size,
        src_start: 0,
        src_size: 0,
        target: p.target,
        fraction: p.fraction,
    };
    let Some(src) = &p.src else {
        return Ok(rule);
    };
    let key = match p.kind {
        BcKind::OutletMappedUniformInlet => "outletPatch",
        _ => "inletPatch",
    };
    let patch = p.patch.as_str();
    if *src == p.patch {
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!(
                "{field}: boundaryField/{patch}/{key}: `{src}` is the patch \
                 itself - the mean it reads would be the mean it writes \
                 (SPEC-LIT 120.6)"
            ),
        });
    }
    let Some(q) = m.patches.iter().find(|q| q.name == *src) else {
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!(
                "{field}: boundaryField/{patch}/{key}: `{src}` names no \
                 patch of this mesh (SPEC-LIT 120.6)"
            ),
        });
    };
    Ok(PatchMeanRule {
        src_start: q.start,
        src_size: q.size,
        ..rule
    })
}

// ==========================================================================
//  SPEC-LIT 120.10 - the recycled inflow
// ==========================================================================

/// The names of SPEC-LIT 120.10's recycled inflow.
fn is_recycled_inflow(name: &str) -> bool {
    matches!(name, "mapped" | "mappedFixedValue" | "turbulentInlet")
}

/// A refusal of the recycled inflow, naming the setting and SPEC-LIT 120.10.
fn recycled_refused(field: &str, setting: &str, why: &str) -> Error {
    Error::Field {
        field: field.to_string(),
        msg: format!("{setting}: {why} (SPEC-LIT 120.10)"),
    }
}

/// One CONSTANT entry of `n_c` components (SPEC-LIT 120.10), read through
/// `F1::parse`: `Ok(None)` when absent, a time-varying one refused by name -
/// no driver runs the timed path for these names.
fn recycled_constant(
    entries: &BTreeMap<String, String>,
    key: &str,
    n_c: usize,
    base: &str,
    field: &str,
) -> Result<Option<[f64; 3]>> {
    let setting = format!("{base}/{key}");
    let Some(f) = F1::parse(entries, key, n_c, &setting, None)? else {
        return Ok(None);
    };
    if !f.is_constant() {
        return Err(recycled_refused(
            field,
            &setting,
            &format!("a time-varying `{key}` is refused on the recycled inflow"),
        ));
    }
    let v = f.eval(0.0);
    if v[..n_c].iter().any(|x| !x.is_finite()) {
        return Err(recycled_refused(field, &setting, &format!("`{key}` is not finite")));
    }
    Ok(Some(v))
}

/// What the recycled-inflow arm seeds on one patch: the rule, and for
/// `turbulentInlet` the seed values `psi_ref + x^0` (`[n * ncomp]`).
struct RecycledSeed {
    mapped: Option<MappedRule>,
    turbulent: Option<TurbulentInletRule>,
    /// `[n * ncomp]` the turbulentInlet seed; empty for `mapped`, whose
    /// seed the post-pass [`resolve_mapped`] writes from the sampled cells.
    values: Vec<Scalar>,
}

/// SPEC-LIT 120.10: parse one recycled-inflow patch - the opt-in, the
/// entries, the refusals by name - for a field of `ncomp` components. The
/// patch occupies `at..at + n` of the flattened boundary.
fn recycled_inflow(
    spec: &PatchFieldSpec,
    n: usize,
    at: usize,
    patch: &str,
    field: &str,
    ncomp: usize,
    aux: &PatchAux,
) -> Result<RecycledSeed> {
    let name = spec.type_name.as_str();
    let base = format!("{field}: boundaryField/{patch}");
    if name == "turbulentInlet" {
        if !aux.inputs.turbulent_inlet {
            return Err(recycled_refused(
                field,
                &base,
                "`turbulentInlet` is refused - its fluctuation must be drawn once \
                 per time step through advance_turbulent_inlet_*, and this setup \
                 was given BcInputs::turbulent_inlet = false, so nothing would; \
                 ofgpu-lowmach and ofgpu-buoyant draw it in a transient run only \
                 (-endTime), and a steady run has no time step to draw in",
            ));
        }
        return turbulent_inlet_seed(spec, n, at, patch, field, ncomp, &base);
    }
    if !aux.inputs.mapped {
        return Err(recycled_refused(
            field,
            &base,
            &format!(
                "`{name}` is refused - its refValue must be rewritten from the \
                 offset plane every outer iteration through update_mapped_*, and \
                 this setup was given BcInputs::mapped = false, so nothing would"
            ),
        ));
    }
    let entries = crate::function1::patch_entries(spec, &base)?;
    // The sampling this solver builds is the nearest-cell sample of an
    // offset plane in the same region: anything else is refused by name.
    if let Some(v) = entries.get("sampleMode") {
        if v.trim() != "nearestCell" {
            return Err(recycled_refused(
                field,
                &format!("{base}/sampleMode"),
                &format!("`{}` is not built - only `nearestCell` is", v.trim()),
            ));
        }
    }
    for key in ["sampleRegion", "samplePatch"] {
        if entries.contains_key(key) {
            return Err(recycled_refused(
                field,
                &format!("{base}/{key}"),
                "sampling another region or another patch is not built - the \
                 sample is the cell holding the face centre plus `offset`",
            ));
        }
    }
    if let Some(v) = entries.get("interpolationScheme") {
        if v.trim() != "cell" {
            return Err(recycled_refused(
                field,
                &format!("{base}/interpolationScheme"),
                &format!(
                    "`{}` is not built - only `cell`, the sampled cell's value, is",
                    v.trim()
                ),
            ));
        }
    }
    for key in ["fieldName", "field"] {
        if let Some(v) = entries.get(key) {
            if v.trim() != field {
                return Err(recycled_refused(
                    field,
                    &format!("{base}/{key}"),
                    &format!("sampling another field (`{}`) is not built", v.trim()),
                ));
            }
        }
    }
    let Some(d) = recycled_constant(&entries, "offset", 3, &base, field)? else {
        return Err(recycled_refused(
            field,
            &format!("{base}/offset"),
            &format!(
                "`{name}` needs an `offset` entry and the patch has none - this \
                 solver reads the sampling offset from the field's patch entry, \
                 not from constant/polyMesh/boundary"
            ),
        ));
    };
    let set_average = match entries.get("setAverage").map(|v| v.trim()) {
        None => false,
        Some("true" | "yes" | "on" | "1") => true,
        Some("false" | "no" | "off" | "0") => false,
        Some(v) => {
            return Err(recycled_refused(
                field,
                &format!("{base}/setAverage"),
                &format!("`{v}` is not a switch"),
            ))
        }
    };
    let average = match recycled_constant(&entries, "average", ncomp, &base, field)? {
        Some(a) if ncomp == 1 => Vec3::new(a[0] as Scalar, 0.0, 0.0),
        Some(a) => Vec3::new(a[0] as Scalar, a[1] as Scalar, a[2] as Scalar),
        None if set_average => {
            return Err(recycled_refused(
                field,
                &format!("{base}/average"),
                "`setAverage` needs an `average` entry and the patch has none",
            ))
        }
        None => Vec3::ZERO,
    };
    Ok(RecycledSeed {
        mapped: Some(MappedRule {
            start: at,
            size: n,
            offset: DVec3::new(d[0], d[1], d[2]),
            cells: Vec::new(),
            set_average,
            average: if set_average { average } else { Vec3::ZERO },
        }),
        turbulent: None,
        values: Vec::new(),
    })
}

/// The names of SPEC-LIT 120.12's synthetic LES inflow.
fn is_synthetic_inflow(name: &str) -> bool {
    matches!(name, "turbulentDigitalFilterInlet" | "turbulentDFSEMInlet")
}

/// SPEC-LIT 120.12: one synthetic-inflow patch of a vector field - the
/// opt-in, the patch frame (120.12b), the entries and the seed, each
/// refusal by name. The patch occupies `at..at + n` of the boundary.
fn synthetic_inflow(
    spec: &PatchFieldSpec,
    n: usize,
    at: usize,
    patch: &str,
    field: &str,
    aux: &PatchAux,
) -> Result<(crate::field::synthetic::SyntheticRule, Vec<Vec3>)> {
    use crate::field::synthetic::{self, SyntheticRule};
    let name = spec.type_name.as_str();
    let base = format!("{field}: boundaryField/{patch}");
    if !aux.inputs.turbulent_inlet {
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!(
                "{base}: `{name}` is refused - its fluctuation must be drawn once per \
                 time step through advance_synthetic_inlet_vector, and this setup was \
                 given BcInputs::turbulent_inlet = false, so nothing would; \
                 ofgpu-lowmach and ofgpu-buoyant draw it in a transient run only \
                 (-endTime), and a steady run has no time step to draw in (SPEC-LIT 120.12)"
            ),
        });
    }
    let entries = crate::function1::patch_entries(spec, &base)?;
    let frame = synthetic::patch_frame(
        &aux.bc_f_local[..n],
        &aux.normal64[..n],
        &aux.mag64[..n],
        field,
        &base,
    )?;
    if name == "turbulentDigitalFilterInlet" {
        let (rule, seed) = synthetic::build_digital_filter(&entries, &frame, at, field, &base)?;
        Ok((SyntheticRule::DigitalFilter(rule), seed))
    } else {
        let (rule, seed) = synthetic::build_dfsem(&entries, &frame, at, field, &base)?;
        Ok((SyntheticRule::Dfsem(rule), seed))
    }
}

/// SPEC-LIT 120.10's `turbulentInlet` entries and its seed (120.10g).
fn turbulent_inlet_seed(
    spec: &PatchFieldSpec,
    n: usize,
    at: usize,
    patch: &str,
    field: &str,
    ncomp: usize,
    base: &str,
) -> Result<RecycledSeed> {
    let entries = crate::function1::patch_entries(spec, base)?;
    let Some(raw) = spec.extra.get("referenceField") else {
        return Err(recycled_refused(
            field,
            &format!("{base}/referenceField"),
            "`turbulentInlet` needs a `referenceField` entry and the patch has none",
        ));
    };
    let reference: Vec<Scalar> = if ncomp == 1 {
        scalar_entry_faces(raw, "referenceField", n, patch, field)?
    } else {
        vector_entry_faces(raw, "referenceField", "vector", n, patch, field)?
            .iter()
            .flat_map(|v| [v.x as Scalar, v.y as Scalar, v.z as Scalar])
            .collect()
    };
    if reference.iter().any(|r| !r.is_finite()) {
        return Err(recycled_refused(
            field,
            &format!("{base}/referenceField"),
            "`referenceField` is not finite",
        ));
    }
    let Some(s) = recycled_constant(&entries, "fluctuationScale", ncomp, base, field)? else {
        return Err(recycled_refused(
            field,
            &format!("{base}/fluctuationScale"),
            "`turbulentInlet` needs a `fluctuationScale` entry and the patch has none",
        ));
    };
    if s[..ncomp].iter().any(|x| *x < 0.0) {
        return Err(recycled_refused(
            field,
            &format!("{base}/fluctuationScale"),
            "`fluctuationScale` is negative - it is an RMS relative to |referenceField|",
        ));
    }
    let alpha = recycled_constant(&entries, "alpha", 1, base, field)?.map_or(0.1, |a| a[0]);
    if !(alpha > 0.0 && alpha <= 1.0) {
        return Err(recycled_refused(
            field,
            &format!("{base}/alpha"),
            &format!("`alpha` {alpha} is outside (0, 1] - (120.10g) has mu = 1 - alpha"),
        ));
    }
    let seed = match entries.get("seed") {
        None => 0u64,
        Some(v) => v.trim().parse::<u64>().map_err(|_| {
            recycled_refused(
                field,
                &format!("{base}/seed"),
                &format!("`{}` is not a non-negative integer", v.trim()),
            )
        })?,
    };
    let scale = if ncomp == 1 {
        Vec3::new(s[0] as Scalar, 0.0, 0.0)
    } else {
        Vec3::new(s[0] as Scalar, s[1] as Scalar, s[2] as Scalar)
    };
    let rule = TurbulentInletRule {
        start: at,
        size: n,
        ncomp,
        reference,
        scale,
        alpha: alpha as Scalar,
        seed,
    };
    // (120.10g)'s x^0. `turbulent_seed` indexes the FLATTENED boundary, so
    // the scratch reaches the patch's own place and is cut there.
    let mut scratch = vec![0.0 as Scalar; (at + n) * ncomp];
    crate::field::mapped::turbulent_seed(&rule, &mut scratch);
    let values = scratch[at * ncomp..].to_vec();
    Ok(RecycledSeed {
        mapped: None,
        turbulent: Some(rule),
        values,
    })
}

/// SPEC-LIT 120.10's post-pass: every mapped rule's sampled cells
/// (120.10a), the cell holding the LOCAL f64 face centre plus `offset` by
/// the parcel walk's point location (`parcels::locate_cell64`), and the seed
/// triple (120.10b)-(120.10c) from the initial cells `psi`
/// (`[n_cells * ncomp]`) into `ref_value` and `value` (`[n_bf * ncomp]`).
/// A sample outside the mesh is refused by name.
fn resolve_mapped(
    rules: &mut [MappedRule],
    ref_value: &mut [Scalar],
    value: &mut [Scalar],
    m: &HostMesh,
    psi: &[Scalar],
    ncomp: usize,
    field: &str,
) -> Result<()> {
    let g = m.geom64();
    for rule in rules.iter_mut() {
        let patch = m
            .patches
            .iter()
            .find(|p| p.start == rule.start && p.size == rule.size)
            .map_or("?", |p| p.name.as_str());
        rule.cells = Vec::with_capacity(rule.size);
        for i in 0..rule.size {
            let x = g.b_cf[rule.start + i] + rule.offset;
            let Some(c) = crate::parcels::locate_cell64(m, x) else {
                let w = m.world64(x);
                return Err(recycled_refused(
                    field,
                    &format!("{field}: boundaryField/{patch}/offset"),
                    &format!(
                        "face {i}'s sample point ({} {} {}) lies in no cell of the mesh",
                        w.x, w.y, w.z
                    ),
                ));
            };
            rule.cells.push(c as Label);
        }
        crate::field::mapped::mapped_values(rule, ncomp, psi, &m.b_mag_sf, ref_value);
        let lo = rule.start * ncomp;
        let hi = (rule.start + rule.size) * ncomp;
        value[lo..hi].copy_from_slice(&ref_value[lo..hi]);
    }
    Ok(())
}

/// [`resolve_mapped`] on a scalar triple, from the builder's `internal`
/// (a short `internal` reads 0 past its end, as the patch loop reads it).
fn resolve_mapped_scalar(
    out: &mut BoundaryTriple<Scalar>,
    m: &HostMesh,
    internal: &[Scalar],
    field: &str,
) -> Result<()> {
    if out.mapped_rules.is_empty() {
        return Ok(());
    }
    let psi: Vec<Scalar> = (0..m.n_cells).map(|c| internal.get(c).copied().unwrap_or(0.0)).collect();
    let mut rules = std::mem::take(&mut out.mapped_rules);
    resolve_mapped(&mut rules, &mut out.ref_value, &mut out.value, m, &psi, 1, field)?;
    out.mapped_rules = rules;
    Ok(())
}

/// [`resolve_mapped`] on a vector triple, through component-fastest flat
/// copies of the cells, `refValue` and the face values.
fn resolve_mapped_vector(
    out: &mut BoundaryTriple<Vec3>,
    m: &HostMesh,
    internal: &[Vec3],
    field: &str,
) -> Result<()> {
    if out.mapped_rules.is_empty() {
        return Ok(());
    }
    let flat = |v: &[Vec3]| -> Vec<Scalar> { v.iter().flat_map(|u| [u.x, u.y, u.z]).collect() };
    let cells: Vec<Vec3> =
        (0..m.n_cells).map(|c| internal.get(c).copied().unwrap_or_default()).collect();
    let psi = flat(&cells);
    let mut rv = flat(&out.ref_value);
    let mut val = flat(&out.value);
    let mut rules = std::mem::take(&mut out.mapped_rules);
    resolve_mapped(&mut rules, &mut rv, &mut val, m, &psi, 3, field)?;
    out.mapped_rules = rules;
    out.ref_value = rv.chunks_exact(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect();
    out.value = val.chunks_exact(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect();
    Ok(())
}

fn inlet_seed(kind: BcKind, n: usize, ref_value: Vec<Vec3>, dm: Vec<Scalar>) -> WallSlipSeed {
    WallSlipSeed {
        kind,
        fr: vec![1.0; n],
        value: ref_value.clone(),
        ref_value,
        ref_grad: vec![Vec3::ZERO; n],
        dm,
    }
}

/// SPEC-LIT 120.3: the wall and slip family on a vector field - the four
/// tensorial names that ride [`BcKind::DirectionMixed`], and
/// `rotatingWallVelocity`, whose wall velocity (120.3g) is a fixedValue at
/// `omega(t) w_f` (a time-varying one a timed patch with `base = 0`,
/// `w = w_f`). `Ok(None)` for every other name. `translatingWallVelocity`
/// rides [`f1_seed_vector`] with the other Function1 conditions.
#[allow(clippy::too_many_arguments)]
fn wall_slip_seed(
    spec: &PatchFieldSpec,
    n: usize,
    patch: &str,
    field: &str,
    aux: &PatchAux,
    internal: &[Vec3],
    f1: Option<&F1Setup>,
    timed: &mut Vec<TimedPatch>,
) -> Result<Option<WallSlipSeed>> {
    match spec.type_name.as_str() {
        // (120.3a) with the case's own F, r and g: `valueFraction` a
        // symmTensor per face (or a scalar read as `F = f I`), `refValue`
        // and `refGradient` the vectors of the same names.
        "directionMixed" => {
            let tensors: Vec<[Scalar; 6]> = match spec.extra.get("valueFraction") {
                Some(raw) => symm_tensor_faces(raw, n, patch, field)?,
                None => {
                    if spec.value_fraction.is_empty() {
                        return Err(Error::Field {
                            field: field.to_string(),
                            msg: format!(
                                "{field}: boundaryField/{patch}/valueFraction: directionMixed \
                                 needs a `valueFraction` entry and the patch has none"
                            ),
                        });
                    }
                    let f = spread(&spec.value_fraction, n, 1.0, "valueFraction", patch)?;
                    (0..n).map(|i| [f[i], 0.0, 0.0, f[i], 0.0, f[i]]).collect()
                }
            };
            let r = spread(&spec.ref_value_v, n, Vec3::ZERO, "refValue", patch)?;
            let g = spread(&spec.ref_gradient_v, n, Vec3::ZERO, "refGradient", patch)?;
            let mut dm = vec![0.0; 12 * n];
            for i in 0..n {
                let t = tensors[i];
                dm[12 * i..12 * i + 12].copy_from_slice(&[
                    t[0], t[1], t[2], t[3], t[4], t[5], r[i].x, r[i].y, r[i].z, g[i].x, g[i].y,
                    g[i].z,
                ]);
            }
            Ok(Some(finished_direction_mixed(n, aux, internal, dm)))
        }

        // (120.3b), as (120.3a) with the F and r of (120.3c): the slip
        // length lambda = (1 - f)/(f Delta_b) - (120.3d) - falls out of the
        // same three numbers. `valueFraction` is required, by name.
        "partialSlip" => {
            if spec.value_fraction.is_empty() {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!(
                        "{field}: boundaryField/{patch}/valueFraction: partialSlip needs a \
                         `valueFraction` entry and the patch has none"
                    ),
                });
            }
            let f = spread(&spec.value_fraction, n, 1.0, "valueFraction", patch)?;
            let u_w = spread(&spec.ref_value_v, n, Vec3::ZERO, "refValue", patch)?;
            let mut dm = vec![0.0; 12 * n];
            for i in 0..n {
                let nn = n3(aux.normal64[i]);
                let c = 1.0 - f[i];
                let nuw = nn.dot(u_w[i]);
                let r = u_w[i] - nn * nuw + nn * (f[i] * nuw);
                dm[12 * i..12 * i + 12].copy_from_slice(&[
                    f[i] + c * nn.x * nn.x,
                    c * nn.x * nn.y,
                    c * nn.x * nn.z,
                    f[i] + c * nn.y * nn.y,
                    c * nn.y * nn.z,
                    f[i] + c * nn.z * nn.z,
                    r.x, r.y, r.z,
                    0.0, 0.0, 0.0,
                ]);
            }
            Ok(Some(finished_direction_mixed(n, aux, internal, dm)))
        }

        // (120.3a) with `F = n n`, `r = U_n`, `g = 0`: the normal component
        // fixed at `U_n`, the tangential free. `fixedValue` is required, by
        // name (SPEC-LIT 120.3).
        "fixedNormalSlip" => {
            let u_n = required_vec3(spec, "fixedValue", patch, field, "fixedNormalSlip")?;
            let mut dm = vec![0.0; 12 * n];
            for i in 0..n {
                let nn = n3(aux.normal64[i]);
                dm[12 * i..12 * i + 12].copy_from_slice(&[
                    nn.x * nn.x,
                    nn.x * nn.y,
                    nn.x * nn.z,
                    nn.y * nn.y,
                    nn.y * nn.z,
                    nn.z * nn.z,
                    u_n.x, u_n.y, u_n.z,
                    0.0, 0.0, 0.0,
                ]);
            }
            Ok(Some(finished_direction_mixed(n, aux, internal, dm)))
        }

        // (120.3a) with `F = n n`, `r = 0`, `g = (I - n n).tau / nu` -
        // (120.3f): no flow through the wall, and the tangential
        // wall-normal gradient `dU_t/dn = tau_t/nu`, `nu` the LAMINAR
        // kinematic viscosity from `BcInputs::nu`. Both `tau` and `nu` are
        // required, each refusing by name (SPEC-LIT 120.3).
        "fixedShearStress" => {
            let setting = format!("{field}: boundaryField/{patch}/tau");
            let raw_tau = spec.extra.get("tau").ok_or_else(|| Error::Field {
                field: field.to_string(),
                msg: format!(
                    "{setting}: fixedShearStress needs a `tau` entry and the patch has none"
                ),
            })?;
            let tau = f1_vec3(raw_tau, &setting, "tau")?;
            let Some(nu) = aux.inputs.nu else {
                return Err(needs(patch, "fixedShearStress", "nu"));
            };
            let mut dm = vec![0.0; 12 * n];
            for i in 0..n {
                let nn = n3(aux.normal64[i]);
                let t = tau - nn * nn.dot(tau);
                dm[12 * i..12 * i + 12].copy_from_slice(&[
                    nn.x * nn.x,
                    nn.x * nn.y,
                    nn.x * nn.z,
                    nn.y * nn.y,
                    nn.y * nn.z,
                    nn.z * nn.z,
                    0.0, 0.0, 0.0,
                    t.x / nu,
                    t.y / nu,
                    t.z / nu,
                ]);
            }
            Ok(Some(finished_direction_mixed(n, aux, internal, dm)))
        }

        // (120.3g): the rigid rotation `a x (x_f - origin)` with the
        // wall-normal part removed, computed in f64 from the f64 face
        // centres and normals (SPEC-LIT 118.2) and rounded once. A constant
        // `omega` is a fixedValue at that number; a time-varying one a
        // timed patch with `base = 0`, `w = w_f`, the scalar `omega`
        // scaling it (SPEC-LIT 120.3).
        "rotatingWallVelocity" => {
            let base = format!("{field}: boundaryField/{patch}");
            let entries = crate::function1::patch_entries(spec, &base)?;
            let setting = format!("{base}/omega");
            let Some(f) = F1::parse(&entries, "omega", 1, &setting, f1.and_then(|s| s.case_dir))?
            else {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!(
                        "{setting}: rotatingWallVelocity needs an `omega` entry and the \
                         patch has none"
                    ),
                });
            };
            let origin = required_vec3(spec, "origin", patch, field, "rotatingWallVelocity")?;
            let axis = required_vec3(spec, "axis", patch, field, "rotatingWallVelocity")?;
            let ox = origin.x as f64;
            let oy = origin.y as f64;
            let oz = origin.z as f64;
            let a = DVec3::new(axis.x as f64, axis.y as f64, axis.z as f64);
            let len = (a.x * a.x + a.y * a.y + a.z * a.z).sqrt();
            if !(len > 0.0) {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!("{setting}: rotatingWallVelocity's `axis` must not be zero"),
                });
            }
            let a = a * (1.0 / len);

            // w_f, in f64, per face (SPEC-LIT 120.3): the rotation with the
            // component normal to the face removed, so a faceted wall
            // carries no flux.
            let w_f: Vec<f64> = (0..n)
                .flat_map(|i| {
                    let c = a.cross(aux.bc_f[i] - DVec3::new(ox, oy, oz));
                    let nn = aux.normal64[i];
                    let w = c - nn * nn.dot(c);
                    [w.x, w.y, w.z]
                })
                .collect();

            if f.is_constant() {
                // The value `TimedPatch::host_values` would write: `(0 +
                // w_f*omega) as Scalar`, one rounding (SPEC-LIT 120.3).
                let omega = f.eval(0.0)[0];
                let ref_value: Vec<Vec3> = w_f
                    .chunks_exact(3)
                    .map(|w| Vec3::new((0.0 + w[0] * omega) as Scalar, (0.0 + w[1] * omega) as Scalar, (0.0 + w[2] * omega) as Scalar))
                    .collect();
                return Ok(Some(WallSlipSeed {
                    kind: BcKind::FixedValue,
                    fr: vec![1.0; n],
                    value: ref_value.clone(),
                    ref_value,
                    ref_grad: vec![Vec3::ZERO; n],
                    dm: vec![0.0; 12 * n],
                }));
            }

            let Some(fs) = f1 else {
                return Err(f1_needs_timed(&setting, field, "setup_vector_field_timed"));
            };
            f.check_range(fs.t_start, fs.t_end)?;
            let tp = TimedPatch {
                patch: patch.to_string(),
                start: aux.at,
                n,
                n_t: 3,
                target: F1Target::RefValue,
                f,
                base: vec![0.0; 3 * n],
                w: w_f,
            };
            let values = tp.host_values(fs.t_start);
            timed.push(tp);
            Ok(Some(WallSlipSeed {
                kind: BcKind::FixedValue,
                fr: vec![1.0; n],
                value: to_vec3s(&values),
                ref_value: to_vec3s(&values),
                ref_grad: vec![Vec3::ZERO; n],
                dm: vec![0.0; 12 * n],
            }))
        }

        _ => Ok(None),
    }
}

// ==========================================================================
//  The atmospheric family (SPEC-LIT 120.9)
// ==========================================================================

/// One patch's Richards & Hoxey (1993) inputs (SPEC-LIT 120.9), every number
/// widened to f64 once.
struct AtmEntry {
    /// `flowDir`, normalised in f64.
    flow_dir: DVec3,
    /// `zDir`, normalised in f64.
    z_dir: DVec3,
    u_ref: f64,
    z_ref: f64,
    kappa: f64,
    cmu: f64,
    /// `z0` per face, m.
    z0: Vec<f64>,
    /// `zGround` per face, m (0 when absent).
    z_ground: Vec<f64>,
}

/// The entries no (120.9) profile reads, refused by name rather than
/// dropped: `d` is a displacement height and `C1`/`C2` are the extended
/// `k` profile of a later paper, neither of which (120.9a)-(120.9e) has.
const ATM_UNREAD: &[&str] = &["d", "C1", "C2"];

/// One CONSTANT scalar of the family. A time-varying Function1 is refused by
/// name, as 120.5's profiles refuse one: no driver runs the timed path for
/// these names. `default` is used when the key is absent; `None` makes the
/// key required.
fn atm_scalar(
    entries: &BTreeMap<String, String>,
    key: &str,
    name: &str,
    base: &str,
    field: &str,
    f1: Option<&F1Setup>,
    default: Option<f64>,
) -> Result<f64> {
    let setting = format!("{base}/{key}");
    let Some(f) = F1::parse(entries, key, 1, &setting, f1.and_then(|s| s.case_dir))? else {
        return default.ok_or_else(|| Error::Field {
            field: field.to_string(),
            msg: format!(
                "{setting}: {name} needs a `{key}` entry and the patch has none \
                 (SPEC-LIT 120.9)"
            ),
        });
    };
    if !f.is_constant() {
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!(
                "{setting}: a time-varying `{key}` is refused on the atmospheric \
                 family - no driver runs the timed path for these names \
                 (SPEC-LIT 120.9)"
            ),
        });
    }
    Ok(f.eval(0.0)[0])
}

/// A direction entry of the family, normalised in f64; zero is refused.
fn atm_dir(spec: &PatchFieldSpec, key: &str, name: &str, patch: &str, field: &str) -> Result<DVec3> {
    let v = required_vec3(spec, key, patch, field, name)?;
    let d = DVec3::new(v.x as f64, v.y as f64, v.z as f64);
    let len = (d.x * d.x + d.y * d.y + d.z * d.z).sqrt();
    if !(len > 0.0) || !len.is_finite() {
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!(
                "{field}: boundaryField/{patch}/{key}: {name}'s `{key}` must be a \
                 non-zero direction (SPEC-LIT 120.9)"
            ),
        });
    }
    Ok(d * (1.0 / len))
}

/// Parse one atmospheric patch entry (SPEC-LIT 120.9), validating every
/// input the profile reads: `flowDir` and `zDir` non-zero, `Uref` and `Zref`
/// constant and positive, `z0` positive at every face, `kappa` and `Cmu`
/// positive (0.41 and 0.09 when absent), `zGround` 0 when absent, and the
/// unread `d`/`C1`/`C2` refused by name.
fn atm_entry(
    spec: &PatchFieldSpec,
    name: &str,
    n: usize,
    patch: &str,
    field: &str,
    f1: Option<&F1Setup>,
) -> Result<AtmEntry> {
    let base = format!("{field}: boundaryField/{patch}");
    if let Some(key) = ATM_UNREAD.iter().find(|k| spec.extra.contains_key(**k)) {
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!(
                "{base}/{key}: {name} does not read `{key}` - the profile is \
                 Richards & Hoxey's (120.9a)-(120.9e), which has no displacement \
                 height and no extended k coefficients; remove the entry \
                 (SPEC-LIT 120.9)"
            ),
        });
    }
    let entries = crate::function1::patch_entries(spec, &base)?;
    let flow_dir = atm_dir(spec, "flowDir", name, patch, field)?;
    let z_dir = atm_dir(spec, "zDir", name, patch, field)?;
    let u_ref = atm_scalar(&entries, "Uref", name, &base, field, f1, None)?;
    let z_ref = atm_scalar(&entries, "Zref", name, &base, field, f1, None)?;
    let kappa = atm_scalar(&entries, "kappa", name, &base, field, f1, Some(0.41))?;
    let cmu = atm_scalar(&entries, "Cmu", name, &base, field, f1, Some(0.09))?;
    for (key, v) in [("Uref", u_ref), ("Zref", z_ref), ("kappa", kappa), ("Cmu", cmu)] {
        if !(v > 0.0) || !v.is_finite() {
            return Err(Error::Field {
                field: field.to_string(),
                msg: format!(
                    "{base}/{key}: {name}'s `{key}` is {v}; it must be positive \
                     (SPEC-LIT 120.9)"
                ),
            });
        }
    }
    let Some(z0_text) = spec.extra.get("z0") else {
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!(
                "{base}/z0: {name} needs the roughness length `z0` (uniform or one \
                 per face) and the patch has none (SPEC-LIT 120.9)"
            ),
        });
    };
    let z0: Vec<f64> = atm_faces(z0_text, "z0", n, patch, field)?
        .into_iter()
        .map(|v| v as f64)
        .collect();
    if let Some((i, v)) = z0.iter().enumerate().find(|(_, v)| !(**v > 0.0)) {
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!(
                "{base}/z0: face {i} has z0 = {v}; the roughness length must be \
                 positive (SPEC-LIT 120.9)"
            ),
        });
    }
    let z_ground: Vec<f64> = match spec.extra.get("zGround") {
        Some(t) => atm_faces(t, "zGround", n, patch, field)?
            .into_iter()
            .map(|v| v as f64)
            .collect(),
        None => vec![0.0; n],
    };
    Ok(AtmEntry { flow_dir, z_dir, u_ref, z_ref, kappa, cmu, z0, z_ground })
}

/// (120.9a)-(120.9e) at face `i`, in f64 from the WORLD face centre
/// (SPEC-LIT 118.7): `(U, k, epsilon, omega)`. `z = max(zDir . x_f -
/// zGround, 0)`; both logarithms are `ln_1p`, `ln((a + z0)/z0) =
/// ln_1p(a/z0)`.
fn atm_face(e: &AtmEntry, aux: &PatchAux, i: usize) -> (DVec3, f64, f64, f64) {
    let z0 = e.z0[i];
    let z = (e.z_dir.dot(aux.bc_f[i]) - e.z_ground[i]).max(0.0);
    let u_star = e.kappa * e.u_ref / (e.z_ref / z0).ln_1p();
    let u = e.flow_dir * (u_star / e.kappa * (z / z0).ln_1p());
    let k = u_star * u_star / e.cmu.sqrt();
    let eps = u_star * u_star * u_star / (e.kappa * (z + z0));
    let omega = u_star / (e.kappa * e.cmu.sqrt() * (z + z0));
    (u, k, eps, omega)
}

/// SPEC-LIT 120.5: the velocity-inlet family on a vector field - the three
/// fixed-value profiles as a `FixedValue` whose per-face value the setup
/// computes once, in f64 from the f64 face centres and unit normals
/// (SPEC-LIT 118.2/118.7) and rounded once, and the five pressure-driven
/// kinds, which seed the section-4 triple the in-loop
/// `update_pressure_inlet_velocity` rewrites from the flux. Every scalar
/// input is read as `rotatingWallVelocity` reads `omega` (SPEC-LIT 120.3);
/// a time-varying Function1 is refused by name. `Ok(None)` for every other
/// name.
#[allow(clippy::too_many_arguments)]
fn velocity_inlet_seed(
    spec: &PatchFieldSpec,
    n: usize,
    patch: &str,
    field: &str,
    aux: &PatchAux,
    internal: &[Vec3],
    f1: Option<&F1Setup>,
) -> Result<Option<WallSlipSeed>> {
    match spec.type_name.as_str() {
        // (120.5a): `U_b = u_n n`, `u_n` the signed SCALAR `refValue` the
        // reader kept verbatim - > 0 points out of the domain, < 0 is an
        // inflow. f64 product with the f64 unit normal, rounded once.
        "surfaceNormalFixedValue" => {
            let base = format!("{field}: boundaryField/{patch}");
            let Some(raw) = spec.extra.get("refValue") else {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!(
                        "{base}/refValue: surfaceNormalFixedValue needs a scalar \
                         `refValue` entry (`uniform <number>` or `nonuniform \
                         List<scalar>`) and the patch has none (SPEC-LIT 120.5)"
                    ),
                });
            };
            let u_n = scalar_ref_value_faces(raw, n, patch, field)?;
            let ref_value: Vec<Vec3> = (0..n)
                .map(|i| {
                    let un = u_n[i] as f64;
                    let nn = aux.normal64[i];
                    Vec3::new(
                        (un * nn.x) as Scalar,
                        (un * nn.y) as Scalar,
                        (un * nn.z) as Scalar,
                    )
                })
                .collect();
            Ok(Some(inlet_seed(
                BcKind::FixedValue,
                n,
                ref_value,
                vec![0.0; 12 * n],
            )))
        }

        // (120.5b): the cylindrical profile - `a = axis/|axis|`,
        // `d = x_f - origin`, `r = d - a (a . d)`, `e_r = r/rho` (0 where
        // `rho = 0`), `omega = 2 pi rpm/60`, and `U_b = u_ax a + u_r e_r +
        // omega (a x r)`, everything in f64 about the world face centre,
        // rounded once.
        "cylindricalInletVelocity" => {
            let base = format!("{field}: boundaryField/{patch}");
            let entries = crate::function1::patch_entries(spec, &base)?;
            let origin = required_vec3(spec, "origin", patch, field, "cylindricalInletVelocity")?;
            let axis = required_vec3(spec, "axis", patch, field, "cylindricalInletVelocity")?;
            let a = DVec3::new(axis.x as f64, axis.y as f64, axis.z as f64);
            let len = (a.x * a.x + a.y * a.y + a.z * a.z).sqrt();
            if !(len > 0.0) {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!(
                        "{base}/axis: cylindricalInletVelocity's `axis` must not be zero"
                    ),
                });
            }
            let a = a * (1.0 / len);
            let u_ax = inlet_scalar(&entries, "axialVelocity", &base, field, f1)?;
            let u_r = inlet_scalar(&entries, "radialVelocity", &base, field, f1)?;
            let rpm = inlet_scalar(&entries, "rpm", &base, field, f1)?;
            let omega = 2.0 * std::f64::consts::PI * rpm / 60.0;
            let (ox, oy, oz) = (origin.x as f64, origin.y as f64, origin.z as f64);
            let ref_value: Vec<Vec3> = (0..n)
                .map(|i| {
                    let d = aux.bc_f[i] - DVec3::new(ox, oy, oz);
                    let r = d - a * a.dot(d);
                    let rho = (r.x * r.x + r.y * r.y + r.z * r.z).sqrt();
                    let e_r = if rho > 0.0 { r * (1.0 / rho) } else { DVec3::ZERO };
                    let w = a.cross(r);
                    Vec3::new(
                        (u_ax * a.x + u_r * e_r.x + omega * w.x) as Scalar,
                        (u_ax * a.y + u_r * e_r.y + omega * w.y) as Scalar,
                        (u_ax * a.z + u_r * e_r.z + omega * w.z) as Scalar,
                    )
                })
                .collect();
            Ok(Some(inlet_seed(
                BcKind::FixedValue,
                n,
                ref_value,
                vec![0.0; 12 * n],
            )))
        }

        // (120.5c): `w = omega (a x r)`, `U_b = -n Q/A + w - n (n . w)` -
        // (120.5b)'s rotation with its face-normal part removed, on top of
        // the flat `flowRateInletVelocity` profile, so the patch carries
        // the flux `-Q` on ANY patch, planar or not. `Q` is
        // `volumetricFlowRate`, else `flowRate`, else `massFlowRate` read
        // as a volume flux (this solver's `rho` is 1). A zero-area patch
        // has no `Q/A` and is refused.
        "swirlFlowRateInletVelocity" => {
            let base = format!("{field}: boundaryField/{patch}");
            let entries = crate::function1::patch_entries(spec, &base)?;
            let origin = required_vec3(spec, "origin", patch, field, "swirlFlowRateInletVelocity")?;
            let axis = required_vec3(spec, "axis", patch, field, "swirlFlowRateInletVelocity")?;
            let a = DVec3::new(axis.x as f64, axis.y as f64, axis.z as f64);
            let len = (a.x * a.x + a.y * a.y + a.z * a.z).sqrt();
            if !(len > 0.0) {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!(
                        "{base}/axis: swirlFlowRateInletVelocity's `axis` must not be zero"
                    ),
                });
            }
            let a = a * (1.0 / len);
            let rpm = inlet_scalar(&entries, "rpm", &base, field, f1)?;
            let omega = 2.0 * std::f64::consts::PI * rpm / 60.0;
            let key = if entries.keys().any(|k| k.starts_with("volumetricFlowRate")) {
                "volumetricFlowRate"
            } else if entries.keys().any(|k| k.starts_with("flowRate")) {
                "flowRate"
            } else {
                "massFlowRate"
            };
            let q = inlet_scalar(&entries, key, &base, field, f1)?;
            if !(aux.total_area > 0.0) {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!(
                        "{base}: swirlFlowRateInletVelocity needs a patch with a \
                         positive area, and this one has zero area"
                    ),
                });
            }
            let (ox, oy, oz) = (origin.x as f64, origin.y as f64, origin.z as f64);
            let q_a = q / aux.total_area as f64;
            let ref_value: Vec<Vec3> = (0..n)
                .map(|i| {
                    let nn = aux.normal64[i];
                    let d = aux.bc_f[i] - DVec3::new(ox, oy, oz);
                    let r = d - a * a.dot(d);
                    // (120.5c): w = omega (a x r), the rigid rotation.
                    let w = a.cross(r) * omega;
                    let nw = nn.dot(w);
                    Vec3::new(
                        (-nn.x * q_a + w.x - nn.x * nw) as Scalar,
                        (-nn.y * q_a + w.y - nn.y * nw) as Scalar,
                        (-nn.z * q_a + w.z - nn.z * nw) as Scalar,
                    )
                })
                .collect();
            Ok(Some(inlet_seed(
                BcKind::FixedValue,
                n,
                ref_value,
                vec![0.0; 12 * n],
            )))
        }

        // (120.5e)-(120.5i): the five pressure-driven kinds. The flux owns
        // the face, so the setup only seeds the triple - `fr = 1` at the
        // case's `value` entry (the internal value where there is none),
        // `ref_grad = 0` - and the caller's `BcInputs::pressure_inlet`
        // promises the in-loop rewrite. A frozen seed with `fr = 1` would be
        // a fixed-velocity inlet under a pressure-inlet name (SPEC-LIT
        // 13.4), so without the opt-in the names are refused.
        "pressureInletVelocity"
        | "pressureInletUniformVelocity"
        | "pressureDirectedInletVelocity"
        | "pressureDirectedInletOutletVelocity"
        | "pressureInletOutletParSlipVelocity" => {
            let name = spec.type_name.as_str();
            if !aux.inputs.pressure_inlet {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!(
                        "{field}: boundaryField/{patch}: `{name}` is refused - its \
                         triple must be rewritten from the flux every outer \
                         iteration through update_pressure_inlet_velocity, and \
                         this setup was given BcInputs::pressure_inlet = false, \
                         so nothing would (SPEC-LIT 120.5)"
                    ),
                });
            }
            // (120.5g)/(120.5h): the flux enters along `inletDirection`,
            // normalised in f64 from the raw text the reader captured and
            // rounded once into the `dm` block's first three slots, the rest
            // of the block zero. A zero direction, and one that does not
            // point into the domain - `d . n > -1e-6` - are refused by name.
            let mut dm = vec![0.0; 12 * n];
            if matches!(name, "pressureDirectedInletVelocity" | "pressureDirectedInletOutletVelocity") {
                let base = format!("{field}: boundaryField/{patch}");
                let Some(raw) = spec.extra.get("inletDirection") else {
                    return Err(Error::Field {
                        field: field.to_string(),
                        msg: format!(
                            "{base}/inletDirection: {name} needs an `inletDirection` \
                             entry and the patch has none (SPEC-LIT 120.5)"
                        ),
                    });
                };
                let d_f = inlet_direction_faces(raw, n, patch, field)?;
                for i in 0..n {
                    let d = d_f[i];
                    let m = (d.x * d.x + d.y * d.y + d.z * d.z).sqrt();
                    if !(m > 0.0) {
                        return Err(Error::Field {
                            field: field.to_string(),
                            msg: format!(
                                "{base}/inletDirection: face {i}'s direction must \
                                 not be zero"
                            ),
                        });
                    }
                    let nn = aux.normal64[i];
                    let dn = d.x * nn.x + d.y * nn.y + d.z * nn.z;
                    if dn > -1e-6 {
                        return Err(Error::Field {
                            field: field.to_string(),
                            msg: format!(
                                "{base}/inletDirection: face {i}'s direction does \
                                 not point into the domain (`d . n` must be \
                                 < -1e-6, is {dn})"
                            ),
                        });
                    }
                    let dn = d * (1.0 / m);
                    dm[12 * i] = dn.x as Scalar;
                    dm[12 * i + 1] = dn.y as Scalar;
                    dm[12 * i + 2] = dn.z as Scalar;
                }
            }
            let kind = BcKind::from_name(name, field, patch)?;
            let value = spread(&spec.value_v, n, Vec3::ZERO, "value", patch)?;
            let ref_value: Vec<Vec3> = (0..n)
                .map(|i| if spec.value_v.is_empty() { internal[i] } else { value[i] })
                .collect();
            Ok(Some(inlet_seed(kind, n, ref_value, dm)))
        }
        _ => Ok(None),
    }
}

#[allow(clippy::too_many_arguments)]
fn vector_patch(
    spec: Option<&PatchFieldSpec>,
    n: usize,
    patch: &str,
    field: &str,
    mesh_kind: PatchKind,
    internal: &[Vec3],
    aux: &PatchAux,
    out: &mut BoundaryTriple<Vec3>,
    at: usize,
    f1: Option<&F1Setup>,
    timed: &mut Vec<TimedPatch>,
    pending: &mut Vec<PendingMean>,
) -> Result<()> {
    let zero = Vec3::default();

    if let Some(forced) = topology_override(mesh_kind) {
        // SPEC-LIT 120.2: a jump name is the pressure's, refused here by
        // name rather than read as the plain couple the mesh forces.
        refuse_vector_jump(spec, patch, field)?;
        for i in 0..n {
            out.kind[at + i] = forced as Label;
            out.fr[at + i] = 0.0;
            out.ref_value[at + i] = zero;
            out.ref_grad[at + i] = zero;
            // For symmetry the normal component is reflected out by the
            // boundary-correction kernel, which needs the face normal; the
            // internal value is the right seed until it runs.
            out.value[at + i] = internal[i];
        }
        return Ok(());
    }

    let Some(spec) = spec else {
        for i in 0..n {
            out.kind[at + i] = BcKind::Calculated as Label;
            out.fr[at + i] = 1.0;
            out.ref_value[at + i] = internal[i];
            out.ref_grad[at + i] = zero;
            out.value[at + i] = internal[i];
        }
        return Ok(());
    };

    // SPEC-LIT 120.1: the Function1 conditions resolve here, before the
    // static arms - the same rule the scalar side runs (a constant IS its
    // static twin, bitwise; a time-varying one needs the timed path).
    if let Some(seed) = f1_seed_vector(spec, n, patch, field, aux, f1, timed)? {
        for i in 0..n {
            out.kind[at + i] = seed.kind as Label;
            out.fr[at + i] = seed.fr[i];
            out.ref_value[at + i] = seed.ref_value[i];
            out.ref_grad[at + i] = seed.ref_grad[i];
            out.value[at + i] =
                seed.ref_value[i] * seed.fr[i] + internal[i] * (1.0 - seed.fr[i]);
        }
        return Ok(());
    }

    // SPEC-LIT 120.3: the wall and slip family, before the static arms for
    // the same reason - the four tensorial names seed the matrix triple
    // (120.3h) whose `dm` block is packed here, and `rotatingWallVelocity`'s
    // value may be timed.
    if let Some(seed) = wall_slip_seed(spec, n, patch, field, aux, internal, f1, timed)? {
        out.dm[at * 12..(at + n) * 12].copy_from_slice(&seed.dm);
        for i in 0..n {
            out.kind[at + i] = seed.kind as Label;
            out.fr[at + i] = seed.fr[i];
            out.ref_value[at + i] = seed.ref_value[i];
            out.ref_grad[at + i] = seed.ref_grad[i];
            out.value[at + i] = seed.value[i];
        }
        return Ok(());
    }

    // SPEC-LIT 120.5: the velocity-inlet family, before the static arms for
    // the same reason - the three fixed-value profiles compute a per-face
    // value the generic arm cannot, and the five pressure-driven kinds carry
    // the opt-in gate and the `inletDirection` they are defined by.
    if let Some(seed) = velocity_inlet_seed(spec, n, patch, field, aux, internal, f1)? {
        out.dm[at * 12..(at + n) * 12].copy_from_slice(&seed.dm);
        for i in 0..n {
            out.kind[at + i] = seed.kind as Label;
            out.fr[at + i] = seed.fr[i];
            out.ref_value[at + i] = seed.ref_value[i];
            out.ref_grad[at + i] = seed.ref_grad[i];
            out.value[at + i] = seed.value[i];
        }
        return Ok(());
    }

    // SPEC-LIT 120.9: the Richards & Hoxey velocity profile (120.9b), a
    // `FixedValue` whose per-face value is computed once in f64 from the
    // world face centre and rounded once - before the static arms, which
    // would take the `value` entry instead. The three scalar profiles map to
    // `FixedValue` too, so they are refused here on the NAME.
    match spec.type_name.as_str() {
        "atmBoundaryLayerInletVelocity" => {
            let e = atm_entry(spec, "atmBoundaryLayerInletVelocity", n, patch, field, f1)?;
            for i in 0..n {
                let (u, _, _, _) = atm_face(&e, aux, i);
                let rv = Vec3::new(u.x as Scalar, u.y as Scalar, u.z as Scalar);
                out.kind[at + i] = BcKind::FixedValue as Label;
                out.fr[at + i] = 1.0;
                out.ref_value[at + i] = rv;
                out.ref_grad[at + i] = zero;
                out.value[at + i] = rv;
            }
            return Ok(());
        }
        "atmBoundaryLayerInletK" | "atmBoundaryLayerInletEpsilon" | "atmBoundaryLayerInletOmega" => {
            return Err(Error::Field {
                field: field.to_string(),
                msg: format!(
                    "{patch}: `{}` is a scalar condition and {field} is a vector \
                     field (SPEC-LIT 120.9)",
                    spec.type_name
                ),
            });
        }
        _ => {}
    }

    // SPEC-LIT 120.12: the synthetic LES inflow, before the static arms for
    // the same reason - both names map to `FixedValue`. The face is a fixed
    // value whose refValue the caller's per-time-step draw rewrites
    // (BcInputs::turbulent_inlet); the seed is the rule's own.
    if is_synthetic_inflow(spec.type_name.as_str()) {
        let (rule, seed) = synthetic_inflow(spec, n, at, patch, field, aux)?;
        for i in 0..n {
            out.kind[at + i] = BcKind::FixedValue as Label;
            out.fr[at + i] = 1.0;
            out.ref_value[at + i] = seed[i];
            out.ref_grad[at + i] = zero;
            out.value[at + i] = seed[i];
        }
        out.synthetic_rules.push(rule);
        return Ok(());
    }

    // SPEC-LIT 120.10: the recycled inflow, before the static arms - all
    // three names map to `FixedValue` and would be read as a plain fixed
    // value at the `value` entry there. The face is a fixed value whose
    // refValue the caller's refresh rewrites (BcInputs::mapped,
    // BcInputs::turbulent_inlet); a mapped seed is written by the post-pass
    // `resolve_mapped_*` once the sampled cells are known.
    if is_recycled_inflow(spec.type_name.as_str()) {
        let seed = recycled_inflow(spec, n, at, patch, field, 3, aux)?;
        for i in 0..n {
            let v = if seed.values.is_empty() {
                internal[i]
            } else {
                Vec3::new(seed.values[3 * i], seed.values[3 * i + 1], seed.values[3 * i + 2])
            };
            out.kind[at + i] = BcKind::FixedValue as Label;
            out.fr[at + i] = 1.0;
            out.ref_value[at + i] = v;
            out.ref_grad[at + i] = zero;
            out.value[at + i] = v;
        }
        out.mapped_rules.extend(seed.mapped);
        out.turbulent_rules.extend(seed.turbulent);
        return Ok(());
    }

    // SPEC-LIT 120.11: the inflow database, before the static arms for the
    // same reason - the name maps to `FixedValue`. The face is a fixed value
    // seeded at t_start and rewritten after each `F1Clock::advance` by the
    // returned `TimedBcs`; a path with no clock refuses it by name.
    if spec.type_name == "timeVaryingMappedFixedValue" {
        let rule =
            crate::field::tvmapped::build_rule(spec, at, patch, field, 3, &aux.bc_f, f1)?;
        let v = rule.host_values(f1.map_or(0.0, |s| s.t_start));
        for i in 0..n {
            let x = Vec3::new(v[3 * i], v[3 * i + 1], v[3 * i + 2]);
            out.kind[at + i] = BcKind::FixedValue as Label;
            out.fr[at + i] = 1.0;
            out.ref_value[at + i] = x;
            out.ref_grad[at + i] = zero;
            out.value[at + i] = x;
        }
        out.tv_rules.push(rule);
        return Ok(());
    }

    // SPEC-LIT 120.14: the VOF family's two velocity names, before the
    // static arms for the same reason - both map to `FixedValue`, and their
    // refValue is rewritten from the current phase fraction once per time
    // step by `Vof::refresh_vof_family` (BcInputs::vof_family). The seed is
    // the cell value with `fr = 1`; the refresh runs before any face is
    // evaluated.
    if is_vof_family(spec.type_name.as_str()) {
        let rule = vof_family_rule(spec, n, patch, field, aux, true)?;
        for i in 0..n {
            out.kind[at + i] = BcKind::FixedValue as Label;
            out.fr[at + i] = 1.0;
            out.ref_value[at + i] = internal[i];
            out.ref_grad[at + i] = zero;
            out.value[at + i] = internal[i];
        }
        out.vof_rules.push(rule);
        return Ok(());
    }

    // SPEC-LIT 120.6: the Outlets II family, before the static arms for the
    // same reason - the triple is rewritten once per outer iteration by
    // `update_patch_means_vector` (the cell value; `fr = 1` for the plain
    // mean, the mapped inlet and the flow-rate outlet, `fr = 0` for the
    // switched mean), where the caller's `BcInputs::patch_means` promises
    // the refresh. `fixedFluxExtrapolatedPressure` is a scalar condition.
    // The source patch stays a NAME until the boundary builders resolve it
    // after the patch loop.
    if matches!(
        spec.type_name.as_str(),
        "fixedMean"
            | "fixedMeanOutletInlet"
            | "fixedFluxExtrapolatedPressure"
            | "outletMappedUniformInlet"
            | "matchedFlowRateOutletVelocity"
    ) {
        let name = spec.type_name.as_str();
        if !aux.inputs.patch_means {
            return Err(Error::Field {
                field: field.to_string(),
                msg: format!(
                    "{field}: boundaryField/{patch}: `{name}` is refused - its \
                     triple must be rewritten from the patch mean every outer \
                     iteration through update_patch_means_vector, and this \
                     setup was given BcInputs::patch_means = false, so nothing \
                     would (SPEC-LIT 120.6)"
                ),
            });
        }
        if name == "fixedFluxExtrapolatedPressure" {
            return Err(Error::Field {
                field: field.to_string(),
                msg: format!(
                    "{patch}: `{name}` is a scalar condition and {field} is a \
                     vector field (SPEC-LIT 120.6)"
                ),
            });
        }
        let base = format!("{field}: boundaryField/{patch}");
        let entries = crate::function1::patch_entries(spec, &base)?;
        let (target, fraction, src) = match name {
            "fixedMean" | "fixedMeanOutletInlet" => {
                let key = "meanValue";
                let setting = format!("{base}/{key}");
                let Some(f) = F1::parse(&entries, key, 3, &setting, None)? else {
                    return Err(Error::Field {
                        field: field.to_string(),
                        msg: format!(
                            "{setting}: the condition needs a `{key}` entry \
                             and the patch has none (SPEC-LIT 120.6)"
                        ),
                    });
                };
                if !f.is_constant() {
                    return Err(Error::Field {
                        field: field.to_string(),
                        msg: format!(
                            "{setting}: a time-varying `{key}` is refused on \
                             the Outlets II family - no driver runs the timed \
                             path for these names (SPEC-LIT 120.6)"
                        ),
                    });
                }
                let v = f.eval(0.0);
                (Vec3::new(v[0] as Scalar, v[1] as Scalar, v[2] as Scalar), 1.0, None)
            }
            "outletMappedUniformInlet" => {
                let p = mean_patch_name(&entries, "outletPatch", &base, field)?;
                let fraction = mean_number(&entries, "fraction", &base, field, false, 1.0)?;
                let key = "offset";
                let setting = format!("{base}/{key}");
                let v = match F1::parse(&entries, key, 3, &setting, None)? {
                    None => Vec3::ZERO,
                    Some(f) if f.is_constant() => {
                        let c = f.eval(0.0);
                        Vec3::new(c[0] as Scalar, c[1] as Scalar, c[2] as Scalar)
                    }
                    Some(_) => {
                        return Err(Error::Field {
                            field: field.to_string(),
                            msg: format!(
                                "{setting}: a time-varying `{key}` is refused \
                                 on the Outlets II family - no driver runs \
                                 the timed path for these names (SPEC-LIT \
                                 120.6)"
                            ),
                        });
                    }
                };
                (v, fraction, Some(p))
            }
            // `matchedFlowRateOutletVelocity` - (120.6e) reads the flux of
            // `inletPatch`; no entry of its own but the patch name.
            _ => {
                let p = mean_patch_name(&entries, "inletPatch", &base, field)?;
                (Vec3::ZERO, 1.0, Some(p))
            }
        };
        let kind = BcKind::from_name(name, field, patch)?;
        let fr0 = match kind {
            BcKind::FixedMeanOutletInlet => 0.0,
            _ => 1.0,
        };
        for i in 0..n {
            out.kind[at + i] = kind as Label;
            out.fr[at + i] = fr0;
            out.ref_value[at + i] = internal[i];
            out.ref_grad[at + i] = zero;
            out.value[at + i] = internal[i];
        }
        pending.push(PendingMean {
            kind,
            patch: patch.to_string(),
            start: at,
            size: n,
            src,
            target,
            fraction: fraction as Scalar,
        });
        return Ok(());
    }

    // SPEC-LIT 120.7: the buoyant pressure family is a SCALAR condition - it
    // writes the solved `p_rgh`. Two of the four names map to `FixedValue`
    // and would slip past the kind arms below, so the check is on the NAME,
    // before any kind is derived from it.
    if matches!(
        spec.type_name.as_str(),
        "prghPressure"
            | "prghTotalPressure"
            | "prghTotalHydrostaticPressure"
            | "uniformDensityHydrostaticPressure"
    ) {
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!(
                "{patch}: `{}` is a scalar condition and {field} is a vector \
                 field (SPEC-LIT 120.7)",
                spec.type_name
            ),
        });
    }

    let kind = BcKind::from_name(&spec.type_name, field, patch)?;

    // SPEC-LIT 120.8: the thermal family is a SCALAR condition - it writes
    // the temperature's triple. Two of the four names map to kinds a vector
    // arm would accept without complaint, so the check is on the NAME,
    // before any kind is derived from it.
    if matches!(
        spec.type_name.as_str(),
        "externalWallHeatFluxTemperature"
            | "turbulentHeatFluxTemperature"
            | "lumpedMassTemperature"
            | "totalFlowRateAdvectiveDiffusive"
    ) {
        return Err(Error::Field {
            field: field.to_string(),
            msg: format!(
                "{patch}: `{}` is a scalar condition and {field} is a vector \
                 field (SPEC-LIT 120.8)",
                spec.type_name
            ),
        });
    }

    // `noSlip` carries no value entry - the whole point of the name is that
    // the value is zero - so it must not fall through to the internal value.
    let no_slip = spec.type_name == "noSlip";

    let value = spread(&spec.value_v, n, zero, "value", patch)?;
    let grad = spread(&spec.gradient_v, n, zero, "gradient", patch)?;
    let rvalue = spread(&spec.ref_value_v, n, zero, "refValue", patch)?;
    let rgrad = spread(&spec.ref_gradient_v, n, zero, "refGradient", patch)?;
    let inlet = spread(&spec.inlet_value_v, n, zero, "inletValue", patch)?;
    let vfrac = spread(&spec.value_fraction, n, 1.0, "valueFraction", patch)?;

    // SPEC-LIT 120.4, (120.4a): `outletValue` on a vector field - required, the same
    // reading the scalar arm above gives it.
    let outlet = match kind {
        BcKind::OutletInlet => {
            if spec.outlet_value_v.is_empty() {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!(
                        "{field}: boundaryField/{patch}/outletValue: \
                         `outletInlet` needs an `outletValue` entry and the \
                         patch has none (SPEC-LIT 120.4)"
                    ),
                });
            }
            spread(&spec.outlet_value_v, n, zero, "outletValue", patch)?
        }
        _ => Vec::new(),
    };

    // `flowRateInletVelocity` names its flow rate one of two ways. Both are a
    // volume flux here, because the whole solver is incompressible and its
    // `rho` is 1: `massFlowRate` and `volumetricFlowRate` are then the same
    // number, and a case that means otherwise has to say so with a density
    // this solver does not carry.
    let flow_rate = match kind {
        BcKind::FlowRateInletVelocity => {
            let q = match spec.number("volumetricFlowRate", patch)? {
                Some(q) => q,
                None => spec.required_number(
                    "massFlowRate",
                    patch,
                    "flowRateInletVelocity (volumetricFlowRate or massFlowRate)",
                )?,
            };
            if !(aux.total_area > 0.0) {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!("flowRateInletVelocity on {patch}: the patch has zero area"),
                });
            }
            Some(q)
        }
        _ => None,
    };

    // A tangential wall velocity on `pressureInletOutletVelocity` is not
    // implemented, and SPEC-LIT 13.4 says so out loud rather than dropping it.
    if kind == BcKind::PressureInletOutletVelocity {
        if let Some(t) = spec.extra.get("tangentialVelocity") {
            if t.split_whitespace().any(|w| matches!(w.parse::<f64>(), Ok(v) if v != 0.0)) {
                return crate::io::contract::unsupported(
                    &format!("{field}: boundaryField/{patch}/tangentialVelocity"),
                    t,
                    &["(0 0 0)"],
                    "a zero tangential velocity",
                    (),
                )
                .map(|_| ());
            }
        }
    }

    for i in 0..n {
        let (fr, rv, rg) = match kind {
            BcKind::FixedValue if no_slip => (1.0, zero, zero),
            BcKind::FixedValue => (1.0, value[i], zero),
            BcKind::FixedGradient => (0.0, zero, grad[i]),
            BcKind::Mixed => (vfrac[i], rvalue[i], rgrad[i]),
            BcKind::InletOutlet => (1.0, inlet[i], zero),

            // SPEC-LIT 120.4, (120.4a): the REVERSE switch, seeded zero-gradient and
            // rewritten by `update_inlet_outlet` under the strict
            // `phi_b > 0` - exactly where `inletOutlet` is refreshed.
            BcKind::OutletInlet => (0.0, outlet[i], zero),

            // SPEC-LIT 120.4, (120.4b)-(120.4d): the Robin outlet, only where the
            // caller promises to refresh it through `field::advective`.
            BcKind::Advective if aux.inputs.advective => (0.0, zero, zero),
            BcKind::Advective => {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!(
                        "{field}: boundaryField/{patch}: `advective` is \
                         refused - its triple must be rewritten every time \
                         step through field::advective, and this setup was \
                         given BcInputs::advective = false, so nothing would \
                         (SPEC-LIT 120.4)"
                    ),
                });
            }

            // Velocity at an open boundary whose pressure is prescribed: the
            // flux sets the velocity where the flow comes IN, and the interior
            // sets it where the flow goes out. Only the normal component is
            // determined - the tangential part of an inflow is not information
            // the boundary has - so the inflow value is n (n.U) taken from the
            // velocity the case supplied. Flux-switched, so the fraction is
            // refreshed each iteration by `update_inlet_outlet`.
            BcKind::PressureInletOutletVelocity => {
                let n_hat = aux.normal[i];
                let u = if spec.value_v.is_empty() {
                    internal[i]
                } else {
                    value[i]
                };
                (1.0, n_hat * u.dot(n_hat), zero)
            }

            // The wall's own velocity, with the wall-normal component removed:
            // a wall that is moving may drag the fluid along it, but it cannot
            // push fluid through itself. On a static mesh that is the entire
            // difference from `fixedValue`, and it is not a small one - a
            // `value` with a normal component would inject mass through the
            // wall. (A moving MESH would add its own normal flux here; ofgpu
            // has no mesh motion, so there is none to add.)
            BcKind::MovingWallVelocity => {
                let n_hat = aux.normal[i];
                let u = value[i];
                (1.0, u - n_hat * u.dot(n_hat), zero)
            }

            // U = -n Q/A: the uniform normal velocity that carries the
            // prescribed volumetric flow rate through the patch. Minus,
            // because Sf points out of the domain and an inlet flows in.
            BcKind::FlowRateInletVelocity => {
                let q = flow_rate.unwrap_or(0.0);
                (1.0, aux.normal[i] * (-q / aux.total_area), zero)
            }

            BcKind::Calculated => (
                1.0,
                if spec.value_v.is_empty() {
                    internal[i]
                } else {
                    value[i]
                },
                zero,
            ),

            // Scalar-only conditions on a vector field: the turbulence inlets,
            // the two pressure conditions, and every wall function. Naming one
            // here is a mistake in the case.
            BcKind::TurbulentIntensityKineticEnergyInlet
            | BcKind::TurbulentMixingLengthDissipationRateInlet
            | BcKind::TurbulentMixingLengthFrequencyInlet
            | BcKind::FixedFluxPressure
            | BcKind::TotalPressure
            | BcKind::NutkWallFunction
            | BcKind::NutUWallFunction
            | BcKind::NutkRoughWallFunction
            | BcKind::NutURoughWallFunction
            | BcKind::NutkAtmRoughWallFunction
            | BcKind::NutUBlendedWallFunction
            | BcKind::NutLowReWallFunction
            | BcKind::EpsilonWallFunction
            | BcKind::OmegaWallFunction
            | BcKind::KqRWallFunction
            | BcKind::KLowReWallFunction
            | BcKind::ThermalWallFunction
            | BcKind::WernerWengleWallFunction
            | BcKind::FixedFluxTemperature
            // SPEC-LIT 39.3: the contact angle is a condition on `alpha`, a
            // scalar. On a vector field it is a mistake in the case.
            | BcKind::ContactAngle
            // SPEC-LIT 47.9: and so is a conjugate interface, which
            // `BcKind::from_name` already refuses on any field but `T`. This
            // arm is what makes that refusal total rather than a name check.
            | BcKind::CoupledTemperature
            // SPEC-LIT 50.8: and so is a radiating wall, which
            // `BcKind::from_name` already refuses on any field but `T`.
            | BcKind::S2sWall
            // SPEC-LIT 52.5/53.3: the fan and the porous jump are conditions
            // on the PRESSURE, a scalar. `BcKind::from_name` already refuses
            // them on any field but `p`; this arm is what makes that refusal
            // total rather than a name check - and note S52.10: the VELOCITY
            // side of a fan patch needs no new condition at all, because
            // `pressureInletOutletVelocity` is exactly right.
            | BcKind::FanPressure
            | BcKind::PorousJumpPressure => {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!(
                        "{patch}: `{}` is a scalar condition and {field} is a vector field",
                        spec.type_name
                    ),
                })
            }

            // SPEC-LIT 120.3: a DirectionMixed face is seeded by
            // `wall_slip_seed` above and never reaches the static arms; this
            // arm is what keeps the match total and the failure loud if that
            // ever changes.
            BcKind::DirectionMixed => {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!(
                        "{patch}: `{}` reached the static arms without its `dm` block \
                         (SPEC-LIT 120.3)",
                        spec.type_name
                    ),
                })
            }

            // SPEC-LIT 119.2: as on the scalar side - `type wedge` belongs
            // on a patch the MESH types `wedge`, which topology_override
            // has already forced before this arm; reaching it here means a
            // field file wrote `wedge` on some other patch, refused by name.
            BcKind::Wedge => {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!(
                        "{patch}: `wedge` is a condition the MESH owns - it \
                         belongs on a patch that constant/polyMesh/boundary \
                         types `wedge`, and this one is not one (SPEC-LIT \
                         119.2)"
                    ),
                })
            }

            BcKind::ZeroGradient | BcKind::Empty | BcKind::Symmetry | BcKind::Cyclic => {
                (0.0, zero, zero)
            }

            // SPEC-LIT 120.5: the five pressure-driven kinds never reach the
            // static arms - `velocity_inlet_seed` above intercepts the name
            // (with its BcInputs::pressure_inlet gate, which refuses where
            // the caller did not opt in). This arm only keeps the match
            // total.
            BcKind::PressureInletVelocity
            | BcKind::PressureInletUniformVelocity
            | BcKind::PressureDirectedInletVelocity
            | BcKind::PressureDirectedInletOutletVelocity
            | BcKind::PressureInletOutletParSlipVelocity => {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!(
                        "{patch}: `{}` reached the static arms without its seed \
                         (SPEC-LIT 120.5)",
                        spec.type_name
                    ),
                })
            }

            // SPEC-LIT 120.6: the Outlets II kinds never reach the static
            // arms - the name check above intercepts them (with its
            // BcInputs::patch_means gate, which refuses where the caller did
            // not opt in). This arm only keeps the match total.
            BcKind::FixedMean
            | BcKind::FixedMeanOutletInlet
            | BcKind::FixedFluxExtrapolatedPressure
            | BcKind::OutletMappedUniformInlet
            | BcKind::MatchedFlowRateOutletVelocity => {
                return Err(Error::Field {
                    field: field.to_string(),
                    msg: format!(
                        "{patch}: `{}` reached the static arms without its seed \
                         (SPEC-LIT 120.6)",
                        spec.type_name
                    ),
                })
            }
        };

        out.kind[at + i] = kind as Label;
        out.fr[at + i] = fr;
        out.ref_value[at + i] = rv;
        out.ref_grad[at + i] = rg;
        out.value[at + i] = rv * fr + internal[i] * (1.0 - fr);
    }

    Ok(())
}

pub fn vector_boundary(
    raw: &RawVectorField,
    m: &HostMesh,
    internal: &[Vec3],
) -> Result<BoundaryTriple<Vec3>> {
    vector_boundary_with(raw, m, internal, BcInputs::default())
}

/// [`vector_boundary`], told what else the case has loaded.
pub fn vector_boundary_with(
    raw: &RawVectorField,
    m: &HostMesh,
    internal: &[Vec3],
    inputs: BcInputs,
) -> Result<BoundaryTriple<Vec3>> {
    let mut out = BoundaryTriple::new(m.n_boundary_faces);
    // No `F1Setup`: a time-varying Function1 is refused here, by name
    // (SPEC-LIT 120.1 - the pre-existing entry points run constants only).
    let mut timed = Vec::new();
    let mut pending = Vec::new();

    for p in &m.patches {
        let cells: Vec<Vec3> = (0..p.size)
            .map(|i| {
                let c = m.b_face_cells[p.start + i] as usize;
                internal.get(c).copied().unwrap_or_default()
            })
            .collect();

        let aux = PatchAux::build(m, p, inputs);

        vector_patch(
            raw.spec(&p.name)?,
            p.size,
            &p.name,
            &raw.name,
            p.kind,
            &cells,
            &aux,
            &mut out,
            p.start,
            None,
            &mut timed,
            &mut pending,
        )?;
    }

    // SPEC-LIT 120.6: resolve each rule's `outletPatch`/`inletPatch` against
    // the mesh now that the loop has seeded every patch - a rule may name a
    // patch either side of its own.
    for p in pending {
        out.mean_rules.push(resolve_mean_rule(p, m, &raw.name)?);
    }
    // SPEC-LIT 120.10: the mapped patches' sampled cells and seed values.
    resolve_mapped_vector(&mut out, m, internal, &raw.name)?;

    Ok(out)
}

/// [`vector_boundary_with`], for a run whose Function1 conditions advance
/// with the clock (SPEC-LIT 120.1): every time-varying patch is evaluated at
/// `t_start` for the initial triple, and its `TimedPatch` comes back for the
/// driver to upload and apply after each `F1Clock::advance`.
pub fn vector_boundary_timed(
    raw: &RawVectorField,
    m: &HostMesh,
    internal: &[Vec3],
    inputs: BcInputs,
    f1: &F1Setup,
) -> Result<(BoundaryTriple<Vec3>, Vec<TimedPatch>)> {
    let mut out = BoundaryTriple::new(m.n_boundary_faces);
    let mut timed = Vec::new();
    let mut pending = Vec::new();

    for p in &m.patches {
        let cells: Vec<Vec3> = (0..p.size)
            .map(|i| {
                let c = m.b_face_cells[p.start + i] as usize;
                internal.get(c).copied().unwrap_or_default()
            })
            .collect();

        let aux = PatchAux::build(m, p, inputs);

        vector_patch(
            raw.spec(&p.name)?,
            p.size,
            &p.name,
            &raw.name,
            p.kind,
            &cells,
            &aux,
            &mut out,
            p.start,
            Some(f1),
            &mut timed,
            &mut pending,
        )?;
    }

    // SPEC-LIT 120.6: resolve each rule's source patch name after the loop,
    // as `vector_boundary_with` does.
    for p in pending {
        out.mean_rules.push(resolve_mean_rule(p, m, &raw.name)?);
    }
    // SPEC-LIT 120.10: the mapped patches' sampled cells and seed values.
    resolve_mapped_vector(&mut out, m, internal, &raw.name)?;

    Ok((out, timed))
}

pub fn upload_vector(
    gpu: &Gpu,
    g: &GpuMesh,
    m: &HostMesh,
    raw: &RawVectorField,
) -> Result<GpuVectorField> {
    let internal = crate::io::fields::expand_vectors(&raw.internal, m.n_cells, &raw.name)?;
    let b = vector_boundary(raw, m, &internal)?;

    Ok(GpuVectorField {
        name: raw.name.clone(),
        n_cells: g.n_cells,
        n_boundary_faces: g.n_boundary_faces,
        f: gpu.upload(&internal)?,
        f0: gpu.upload(&internal)?,
        // Both old levels start on the initial field; leaving psi^{n-2} at
        // zero would make the first BDF2 step differentiate a discontinuity
        // that never happened.
        f00: gpu.upload(&internal)?,
        bf: gpu.upload(&b.value)?,
        fr: gpu.upload(&b.fr)?,
        ref_value: gpu.upload(&b.ref_value)?,
        ref_grad: gpu.upload(&b.ref_grad)?,
        bc_kind: gpu.upload(&b.kind)?,
        dm: gpu.upload(&b.dm)?,
        mean_rules: b.mean_rules,
        mapped: crate::field::mapped::upload_mapped(gpu, b.mapped_rules)?,
        turbulent: crate::field::mapped::upload_turbulent(gpu, b.turbulent_rules)?,
        synthetic: crate::field::synthetic::upload_synthetic(gpu, b.synthetic_rules)?,
        vof_rules: b.vof_rules,
    })
}

pub fn download_vector(
    gpu: &Gpu,
    g: &GpuMesh,
    f: &GpuVectorField,
    template: &RawVectorField,
) -> Result<RawVectorField> {
    let internal = gpu.download(&f.f)?;
    let bvals = gpu.download(&f.bf)?;

    let mut boundary: BTreeMap<String, PatchFieldSpec> = BTreeMap::new();
    for p in &g.patches {
        let mut spec = template
            .spec(&p.name)?
            .cloned()
            .unwrap_or_else(|| PatchFieldSpec {
                type_name: "calculated".to_string(),
                ..Default::default()
            });
        spec.value_v = bvals[p.start..p.start + p.size].to_vec();
        spec.value.clear();
        boundary.insert(p.name.clone(), spec);
    }

    Ok(RawVectorField {
        name: f.name.clone(),
        dimensions: template.dimensions.clone(),
        internal,
        boundary,
        boundary_patterns: Vec::new(),
    })
}

// ==========================================================================
//  In-place setup, used by the drivers
// ==========================================================================
//
// The drivers construct a field with `GpuScalarField::zeros`, hand it to a
// model that wants to own it, and only then have the case file to fill it
// from. So these fill an EXISTING field rather than returning a new one -
// the same translation as `upload_scalar`, written into buffers that already
// exist. No reallocation, and a model keeps the field it was given.

/// Fill an existing device scalar field from a parsed case field.
pub fn setup_scalar_field(
    gpu: &Gpu,
    f: &mut GpuScalarField,
    raw: &RawScalarField,
    m: &HostMesh,
) -> Result<()> {
    let internal = crate::io::fields::expand_scalars(&raw.internal, m.n_cells, &raw.name)?;
    let b = scalar_boundary(raw, m, &internal)?;

    gpu.write(&mut f.f, &internal)?;
    gpu.write(&mut f.f0, &internal)?;
    gpu.write(&mut f.f00, &internal)?;
    gpu.write(&mut f.bf, &b.value)?;
    gpu.write(&mut f.fr, &b.fr)?;
    gpu.write(&mut f.ref_value, &b.ref_value)?;
    gpu.write(&mut f.ref_grad, &b.ref_grad)?;
    gpu.write(&mut f.bc_kind, &b.kind)?;
    // SPEC-LIT 120.6: the Outlets II rules the triple's seed came with.
    f.mean_rules = b.mean_rules;
    // SPEC-LIT 120.10: the recycled-inflow rules, onto the device.
    f.mapped = crate::field::mapped::upload_mapped(gpu, b.mapped_rules)?;
    // SPEC-LIT 120.2: the cyclic jump array and its flux laws.
    f.cyclic_jump = upload_cyclic_jump(gpu, b.has_jump, &b.jump_rules)?;
    gpu.write(&mut f.jump, &b.jump)?;
    f.turbulent = crate::field::mapped::upload_turbulent(gpu, b.turbulent_rules)?;
    Ok(())
}

/// [`setup_scalar_field`], told what else the case has loaded, for the
/// conditions defined in terms of another field.
pub fn setup_scalar_field_with(
    gpu: &Gpu,
    f: &mut GpuScalarField,
    raw: &RawScalarField,
    m: &HostMesh,
    inputs: BcInputs,
) -> Result<()> {
    let internal = crate::io::fields::expand_scalars(&raw.internal, m.n_cells, &raw.name)?;
    let b = scalar_boundary_with(raw, m, &internal, inputs)?;

    gpu.write(&mut f.f, &internal)?;
    gpu.write(&mut f.f0, &internal)?;
    gpu.write(&mut f.f00, &internal)?;
    gpu.write(&mut f.bf, &b.value)?;
    gpu.write(&mut f.fr, &b.fr)?;
    gpu.write(&mut f.ref_value, &b.ref_value)?;
    gpu.write(&mut f.ref_grad, &b.ref_grad)?;
    gpu.write(&mut f.bc_kind, &b.kind)?;
    // SPEC-LIT 120.6: the Outlets II rules the triple's seed came with.
    f.mean_rules = b.mean_rules;
    // SPEC-LIT 120.14: the VOF-family rules, rewritten by `Vof` per step.
    f.vof_rules = b.vof_rules;
    // SPEC-LIT 120.10: the recycled-inflow rules, onto the device.
    f.mapped = crate::field::mapped::upload_mapped(gpu, b.mapped_rules)?;
    // SPEC-LIT 120.2: the cyclic jump array and its flux laws.
    f.cyclic_jump = upload_cyclic_jump(gpu, b.has_jump, &b.jump_rules)?;
    gpu.write(&mut f.jump, &b.jump)?;
    f.turbulent = crate::field::mapped::upload_turbulent(gpu, b.turbulent_rules)?;
    Ok(())
}

/// [`setup_vector_field`], told what else the case has loaded.
pub fn setup_vector_field_with(
    gpu: &Gpu,
    f: &mut GpuVectorField,
    raw: &RawVectorField,
    m: &HostMesh,
    inputs: BcInputs,
) -> Result<()> {
    let internal = crate::io::fields::expand_vectors(&raw.internal, m.n_cells, &raw.name)?;
    let b = vector_boundary_with(raw, m, &internal, inputs)?;

    gpu.write(&mut f.f, &internal)?;
    gpu.write(&mut f.f0, &internal)?;
    gpu.write(&mut f.f00, &internal)?;
    gpu.write(&mut f.bf, &b.value)?;
    gpu.write(&mut f.fr, &b.fr)?;
    gpu.write(&mut f.ref_value, &b.ref_value)?;
    gpu.write(&mut f.ref_grad, &b.ref_grad)?;
    gpu.write(&mut f.bc_kind, &b.kind)?;
    gpu.write(&mut f.dm, &b.dm)?;
    // SPEC-LIT 120.6: the Outlets II rules the triple's seed came with.
    f.mean_rules = b.mean_rules;
    // SPEC-LIT 120.14: the VOF-family rules, rewritten by `Vof` per step.
    f.vof_rules = b.vof_rules;
    // SPEC-LIT 120.10: the recycled-inflow rules, onto the device.
    f.mapped = crate::field::mapped::upload_mapped(gpu, b.mapped_rules)?;
    f.turbulent = crate::field::mapped::upload_turbulent(gpu, b.turbulent_rules)?;
    // SPEC-LIT 120.12: the synthetic LES inflow rules, with their state.
    f.synthetic = crate::field::synthetic::upload_synthetic(gpu, b.synthetic_rules)?;
    Ok(())
}

/// Fill an existing device vector field from a parsed case field.
pub fn setup_vector_field(
    gpu: &Gpu,
    f: &mut GpuVectorField,
    raw: &RawVectorField,
    m: &HostMesh,
) -> Result<()> {
    let internal = crate::io::fields::expand_vectors(&raw.internal, m.n_cells, &raw.name)?;
    let b = vector_boundary(raw, m, &internal)?;

    gpu.write(&mut f.f, &internal)?;
    gpu.write(&mut f.f0, &internal)?;
    gpu.write(&mut f.f00, &internal)?;
    gpu.write(&mut f.bf, &b.value)?;
    gpu.write(&mut f.fr, &b.fr)?;
    gpu.write(&mut f.ref_value, &b.ref_value)?;
    gpu.write(&mut f.ref_grad, &b.ref_grad)?;
    gpu.write(&mut f.bc_kind, &b.kind)?;
    gpu.write(&mut f.dm, &b.dm)?;
    // SPEC-LIT 120.6: the Outlets II rules the triple's seed came with.
    f.mean_rules = b.mean_rules;
    // SPEC-LIT 120.10: the recycled-inflow rules, onto the device.
    f.mapped = crate::field::mapped::upload_mapped(gpu, b.mapped_rules)?;
    f.turbulent = crate::field::mapped::upload_turbulent(gpu, b.turbulent_rules)?;
    // SPEC-LIT 120.12: the synthetic LES inflow rules, with their state.
    f.synthetic = crate::field::synthetic::upload_synthetic(gpu, b.synthetic_rules)?;
    Ok(())
}

/// As [`setup_scalar_field_with`], plus the timed patches uploaded (SPEC-LIT
/// 120.1): the driver applies the returned `TimedBcs` after each
/// `F1Clock::advance`, and the triple already holds the patch at `t_start`.
pub fn setup_scalar_field_timed(
    gpu: &Gpu,
    f: &mut GpuScalarField,
    raw: &RawScalarField,
    m: &HostMesh,
    inputs: BcInputs,
    f1: &F1Setup,
) -> Result<TimedBcs> {
    let internal = crate::io::fields::expand_scalars(&raw.internal, m.n_cells, &raw.name)?;
    let (b, timed) = scalar_boundary_timed(raw, m, &internal, inputs, f1)?;

    gpu.write(&mut f.f, &internal)?;
    gpu.write(&mut f.f0, &internal)?;
    gpu.write(&mut f.f00, &internal)?;
    gpu.write(&mut f.bf, &b.value)?;
    gpu.write(&mut f.fr, &b.fr)?;
    gpu.write(&mut f.ref_value, &b.ref_value)?;
    gpu.write(&mut f.ref_grad, &b.ref_grad)?;
    gpu.write(&mut f.bc_kind, &b.kind)?;
    // SPEC-LIT 120.6: the Outlets II rules the triple's seed came with.
    f.mean_rules = b.mean_rules;
    // SPEC-LIT 120.14: the VOF-family rules, rewritten by `Vof` per step.
    f.vof_rules = b.vof_rules;
    // SPEC-LIT 120.10: the recycled-inflow rules, onto the device.
    f.mapped = crate::field::mapped::upload_mapped(gpu, b.mapped_rules)?;
    // SPEC-LIT 120.2: the cyclic jump array and its flux laws.
    f.cyclic_jump = upload_cyclic_jump(gpu, b.has_jump, &b.jump_rules)?;
    gpu.write(&mut f.jump, &b.jump)?;
    f.turbulent = crate::field::mapped::upload_turbulent(gpu, b.turbulent_rules)?;
    // SPEC-LIT 120.11: the inflow-database patches ride the same clock.
    TimedBcs::upload_with_tv(gpu, &timed, &b.tv_rules)
}

/// As [`setup_vector_field_with`], plus the timed patches uploaded (SPEC-LIT
/// 120.1): the driver applies the returned `TimedBcs` after each
/// `F1Clock::advance`, and the triple already holds the patch at `t_start`.
pub fn setup_vector_field_timed(
    gpu: &Gpu,
    f: &mut GpuVectorField,
    raw: &RawVectorField,
    m: &HostMesh,
    inputs: BcInputs,
    f1: &F1Setup,
) -> Result<TimedBcs> {
    let internal = crate::io::fields::expand_vectors(&raw.internal, m.n_cells, &raw.name)?;
    let (b, timed) = vector_boundary_timed(raw, m, &internal, inputs, f1)?;

    gpu.write(&mut f.f, &internal)?;
    gpu.write(&mut f.f0, &internal)?;
    gpu.write(&mut f.f00, &internal)?;
    gpu.write(&mut f.bf, &b.value)?;
    gpu.write(&mut f.fr, &b.fr)?;
    gpu.write(&mut f.ref_value, &b.ref_value)?;
    gpu.write(&mut f.ref_grad, &b.ref_grad)?;
    gpu.write(&mut f.bc_kind, &b.kind)?;
    gpu.write(&mut f.dm, &b.dm)?;
    // SPEC-LIT 120.6: the Outlets II rules the triple's seed came with.
    f.mean_rules = b.mean_rules;
    // SPEC-LIT 120.14: the VOF-family rules, rewritten by `Vof` per step.
    f.vof_rules = b.vof_rules;
    // SPEC-LIT 120.10: the recycled-inflow rules, onto the device.
    f.mapped = crate::field::mapped::upload_mapped(gpu, b.mapped_rules)?;
    f.turbulent = crate::field::mapped::upload_turbulent(gpu, b.turbulent_rules)?;
    // SPEC-LIT 120.12: the synthetic LES inflow rules, with their state.
    f.synthetic = crate::field::synthetic::upload_synthetic(gpu, b.synthetic_rules)?;
    // SPEC-LIT 120.11: the inflow-database patches ride the same clock.
    TimedBcs::upload_with_tv(gpu, &timed, &b.tv_rules)
}

/// Copy a device scalar field's numbers back into a case field for writing.
///
/// Only the NUMBERS. `out` keeps its own patch types, because those came from
/// the case the run started with: a patch written as `nutkWallFunction` must
/// still say `nutkWallFunction` afterwards, even though the solver treats it
/// as a value it computes. Writing back the solver's view of a patch would
/// quietly rewrite the case on every output.
pub fn harvest_scalar_field(
    gpu: &Gpu,
    out: &mut RawScalarField,
    f: &GpuScalarField,
    m: &HostMesh,
) -> Result<()> {
    place_scalar_field(out, gpu.download(&f.f)?, &gpu.download(&f.bf)?, m)
}

/// The part of [`harvest_scalar_field`] after the copy: the values of the
/// cells and of the boundary faces into `out`.
pub fn place_scalar_field(
    out: &mut RawScalarField,
    cells: Vec<Scalar>,
    bvals: &[Scalar],
    m: &HostMesh,
) -> Result<()> {
    out.internal = cells;

    // A pattern key is expanded into one entry per patch it governs, so the
    // written file names every patch explicitly and can be read back as the
    // start time of another run.
    let expanded = expand_patterns(&out.boundary, &out.boundary_patterns, m)?;
    if let Some(b) = expanded {
        out.boundary = b;
        out.boundary_patterns.clear();
    }

    for p in &m.patches {
        if let Some(spec) = out.boundary.get_mut(&p.name) {
            spec.value = bvals[p.start..p.start + p.size].to_vec();
        }
    }
    Ok(())
}

/// [`harvest_scalar_field`] for a vector field.
pub fn harvest_vector_field(
    gpu: &Gpu,
    out: &mut RawVectorField,
    f: &GpuVectorField,
    m: &HostMesh,
) -> Result<()> {
    place_vector_field(out, gpu.download(&f.f)?, &gpu.download(&f.bf)?, m)
}

/// [`place_scalar_field`] for a vector field.
pub fn place_vector_field(out: &mut RawVectorField, cells: Vec<Vec3>, bvals: &[Vec3], m: &HostMesh) -> Result<()> {
    out.internal = cells;

    let expanded = expand_patterns(&out.boundary, &out.boundary_patterns, m)?;
    if let Some(b) = expanded {
        out.boundary = b;
        out.boundary_patterns.clear();
    }

    for p in &m.patches {
        if let Some(spec) = out.boundary.get_mut(&p.name) {
            spec.value_v = bvals[p.start..p.start + p.size].to_vec();
        }
    }
    Ok(())
}

/// One flag per boundary face, computed from `raw`'s OWN patch types by
/// `test`.
///
/// **SPEC-LIT §15.5, and a correctness requirement.** The decision must come
/// from each field's own patch type, never from another field's. Deriving
/// `nut`'s treatment from `epsilon`'s produces two opposite silent failures: a
/// `fixedValue 0` on `nut` (the correct low-Re setup) overwritten by a wall
/// function because `epsilon` asked for one, and a `nutkWallFunction` left
/// inert because `epsilon` did not. Both give a plausible field and a wrong
/// wall shear.
///
/// A patch the field file does not name gets `false`.
///
/// **The topology decides first** (SPEC-LIT §15.5): a patch whose kind the
/// mesh fixes - empty, cyclic, processor, wedge, symmetry, the kinds
/// `topology_override` overrides - gets `false` before its entry is read,
/// whatever type name the field file gives it, the order `scalar_patch`
/// uses. A type name on such a patch is therefore never read here at all.
/// It is how the JSONC catch-all rule's wall-function names on a cyclic pair
/// stopped pinning the seam cells as wall cells (§32.5.3.1).
pub fn faces_where(
    raw: &RawScalarField,
    m: &HostMesh,
    test: fn(BcKind) -> bool,
) -> Result<Vec<bool>> {
    let mut flags = vec![false; m.n_boundary_faces];

    for p in &m.patches {
        if topology_override(p.kind).is_some() {
            continue;
        }
        let Some(spec) = raw.spec(&p.name)? else {
            continue;
        };
        if !test(BcKind::from_name(&spec.type_name, &raw.name, &p.name)?) {
            continue;
        }
        for i in 0..p.size {
            flags[p.start + i] = true;
        }
    }

    Ok(flags)
}

/// SPEC-LIT 120.8: the thermal faces and lumps `raw`'s OWN patch types name -
/// what [`crate::energy::Energy::set_thermal_walls`] takes. Each patch
/// carrying one of the three `Mixed`-kind names is parsed once by the same
/// helper [`scalar_patch`]'s seed reads, then expanded per face:
///
/// * `mode flux`: `h = 0`, `q_in = q`; `mode power`: `h = 0`, `q_in = Q/A`
///   with `A` the patch area summed in f64; `mode coefficient`: `h`, `Ta`,
///   `emissivity` and (120.8a)'s `r_layers`, `q_in = 0`;
/// * `lumpedMassTemperature`: `h = 0`, `t_inf = T_m^0`, plus a
///   [`crate::cht::ambient::LumpedMass`] holding the faces' boundary-face indices, their
///   f64 areas and `mass*Cp`;
/// * `totalFlowRateAdvectiveDiffusive`: `t_inf = T_in`, `advective`.
///
/// Patches with other types are skipped; a caller hands the result over
/// unchanged, whatever else `T` carries. So is every patch whose kind the
/// topology overrides, before its entry is read (SPEC-LIT §15.5, the rule
/// [`faces_where`] applies): a heat-flux name on a cyclic or empty patch
/// contributes no face.
pub fn thermal_walls(
    raw: &RawScalarField,
    m: &HostMesh,
) -> Result<crate::cht::ambient::ThermalWalls> {
    use crate::cht::ambient::{LumpedMass, ThermalFace, ThermalWalls as Walls};
    let mut walls = Walls::default();
    let cf = m.geom64();
    for p in &m.patches {
        if topology_override(p.kind).is_some() {
            continue;
        }
        let Some(spec) = raw.spec(&p.name)? else {
            continue;
        };
        if !matches!(
            spec.type_name.as_str(),
            "externalWallHeatFluxTemperature"
                | "lumpedMassTemperature"
                | "totalFlowRateAdvectiveDiffusive"
        ) {
            continue;
        }
        let n = p.size;
        let at = p.start;
        let mags: Vec<f64> = (0..n)
            .map(|i| cf.b_mag_sf.get(at + i).copied().unwrap_or(0.0))
            .collect();
        let e = thermal_entry(spec, n, &mags, &p.name, &raw.name)?;
        match e.mode {
            ThermalMode::Coefficient => {
                for i in 0..n {
                    walls.faces.push(ThermalFace {
                        bf: at + i,
                        h: e.h,
                        t_inf: e.ta,
                        emissivity: e.emissivity,
                        r_layers: e.r_layers,
                        q_in: 0.0,
                        advective: false,
                    });
                }
            }
            ThermalMode::Flux | ThermalMode::Power => {
                for i in 0..n {
                    walls.faces.push(ThermalFace {
                        bf: at + i,
                        h: 0.0,
                        t_inf: 0.0,
                        emissivity: 0.0,
                        r_layers: 0.0,
                        q_in: e.q_in,
                        advective: false,
                    });
                }
            }
            ThermalMode::Lump => {
                // The lump names its faces by flattened boundary-face index,
                // as `ThermalFace::bf` does; `Energy::set_thermal_walls` maps
                // each to its position in the face list once.
                for i in 0..n {
                    walls.faces.push(ThermalFace {
                        bf: at + i,
                        h: 0.0,
                        t_inf: e.t0,
                        emissivity: 0.0,
                        r_layers: 0.0,
                        q_in: 0.0,
                        advective: false,
                    });
                }
                walls.lumps.push(LumpedMass {
                    patch: p.name.clone(),
                    faces: (0..n).map(|i| at + i).collect(),
                    area: mags.clone(),
                    mass_cp: e.mass_cp,
                    t0: e.t0,
                });
            }
            ThermalMode::Danckwerts => {
                for i in 0..n {
                    walls.faces.push(ThermalFace {
                        bf: at + i,
                        h: 0.0,
                        t_inf: e.t_in,
                        emissivity: 0.0,
                        r_layers: 0.0,
                        q_in: 0.0,
                        advective: true,
                    });
                }
            }
        }
    }
    Ok(walls)
}

/// Which faces constrain their wall-adjacent CELL, from `epsilon`'s or
/// `omega`'s own patch types (SPEC-LIT §15.5).
pub fn wall_cell_faces(raw: &RawScalarField, m: &HostMesh) -> Result<Vec<bool>> {
    faces_where(raw, m, BcKind::constrains_wall_cell)
}

/// Which faces get a wall value for `nu_t`, from `nut`'s own patch types.
///
/// `nutLowReWallFunction` is deliberately NOT one of them - SPEC-LIT §15.2.
pub fn nut_wall_faces(raw: &RawScalarField, m: &HostMesh) -> Result<Vec<bool>> {
    faces_where(raw, m, BcKind::is_nut_wall_function)
}

/// Which faces get the Werner-Wengle LES wall model, from `nut`'s own patch
/// types - SPEC-LIT §30.1. The LES mirror of [`nut_wall_faces`], and
/// deliberately a different test: a `wernerWengleWallFunction` face is not a
/// `nutkWallFunction`/`nutUWallFunction` one, and feeding it to the RAS
/// `WallData` machinery would route it through a kernel that reads `k` or
/// runs a Newton solve neither of which this wall model uses.
pub fn les_nut_wall_faces(raw: &RawScalarField, m: &HostMesh) -> Result<Vec<bool>> {
    faces_where(raw, m, BcKind::is_werner_wengle_wall_function)
}

/// The `nut` patch types that only an LES wall pass evaluates, and the SPEC-LIT section of each. T20-TRB-07b appends
/// `("equilibriumODEWallModel", "165")`.
pub const LES_ONLY_NUT_TYPES: &[(&str, &str)] = &[("wernerWengleWallFunction", "30.1")];

/// SPEC-LIT §162.7 (R-W1): under a RAS model refuse the first non-topology patch whose `nut` names one of them.
///
/// Every RAS route reads `nut`'s wall faces through [`nut_wall_faces`], which
/// skips these names, so such a wall would run zero-gradient `nu_t` with no
/// wall model. Topology patches are skipped first (SPEC-LIT §15.5's rule,
/// [`faces_where`]'s order).
pub fn refuse_les_wall_models_under_ras(nut: &RawScalarField, m: &HostMesh) -> Result<()> {
    for p in &m.patches {
        if topology_override(p.kind).is_some() {
            continue;
        }
        let Some(spec) = nut.spec(&p.name)? else {
            continue;
        };
        if let Some((t, sec)) = LES_ONLY_NUT_TYPES.iter().find(|(t, _)| *t == spec.type_name) {
            return Err(Error::Config(format!(
                "{}: patch \"{}\" gives nut {t}, an LES wall model (SPEC-LIT {sec}), but this case runs \
                 a RAS model, whose wall treatment is SPEC-LIT 29.1's; give nut a RAS wall function \
                 (nutkWallFunction, nutUWallFunction) or nutLowReWallFunction, or run the case as \
                 simulationType LES",
                nut.name, p.name
            )));
        }
    }
    Ok(())
}

/// The old single-flag entry point, kept for callers that have only the
/// dissipation field to hand.
///
/// It answers the `epsilon`/`omega` question - which wall CELLS are
/// constrained - and nothing else. Anything asking about `nu_t` must use
/// [`nut_wall_faces`] and `nut`'s own file.
pub fn wall_function_faces(raw: &RawScalarField, m: &HostMesh) -> Result<Vec<bool>> {
    wall_cell_faces(raw, m)
}

/// Expand every pattern key into one entry per patch it governs.
///
/// `None` when there is nothing to expand, so the common case allocates
/// nothing.
fn expand_patterns(
    boundary: &BTreeMap<String, PatchFieldSpec>,
    patterns: &[String],
    m: &HostMesh,
) -> Result<Option<BTreeMap<String, PatchFieldSpec>>> {
    if patterns.is_empty() {
        return Ok(None);
    }

    let mut out: BTreeMap<String, PatchFieldSpec> = BTreeMap::new();
    for p in &m.patches {
        if let Some(key) = crate::io::fields::governing_key(boundary, patterns, &p.name)? {
            if let Some(spec) = boundary.get(&key) {
                out.insert(p.name.clone(), spec.clone());
            }
        }
    }

    Ok(Some(out))
}

/// The `nut` patch types a Spalart-Allmaras run accepts (SPEC-LIT §56.7,
/// T20-TRB-02a D6): SA has no `k`, and its `correct_nut` never calls
/// `update_nut`, so a k-based wall function would leave the wall at the
/// first cell's nu_t - `nutLowReWallFunction` (nu_t = 0) is the one wall
/// type. The same list `ofgpu-compressible`'s `check_nut_bcs` reads.
pub const SA_NUT_TYPES: &[&str] = &[
    "calculated",
    "fixedValue",
    "zeroGradient",
    "nutLowReWallFunction",
    "empty",
    "symmetry",
    "symmetryPlane",
    "wedge",
    "cyclic",
];

/// SPEC-LIT §56.7 (T20-TRB-02a D6, docs/17 A154): refuse a `nut` whose patch
/// types name a k-based wall function under SpalartAllmaras and its
/// SA-background hybrids (D17-U01b), in
/// `ofgpu-lowmach`, `ofgpu-buoyant` and `ofgpu-sa`. `Ok` for `None` and for
/// a field whose every patch type is in [`SA_NUT_TYPES`]; otherwise the
/// first offending patch in the map's order, by name. `source` names where
/// the field came from (a `0/nut` path or the JSONC `patches[]`).
pub fn refuse_sa_nut_wall_functions(nut: Option<&RawScalarField>, source: &str) -> Result<()> {
    let Some(nut) = nut else { return Ok(()) };
    for (patch, spec) in &nut.boundary {
        let t = spec.type_name.as_str();
        if !SA_NUT_TYPES.contains(&t) {
            return Err(Error::Config(format!(
                "{source}: patch \"{patch}\" gives nut {t}, a wall function SpalartAllmaras \
                 cannot evaluate - it has no k, so the wall would keep the first cell's nu_t \
                 (SPEC-LIT 56.7). Under SpalartAllmaras the wall's nut is nutLowReWallFunction \
                 (nu_t = 0 at the wall): state that type (a JSONC case: \"wallTreatment\": \
                 \"lowRe\"; ofgpu-generate-mesh: -wallModel lowRe). Accepted: {}",
                SA_NUT_TYPES.join(", ")
            )));
        }
    }
    Ok(())
}

/// The `k` patch types LES kEqn refuses (SPEC-LIT §162.5, R-K2): the RAS
/// wall functions that set `k` from a y+ law. `kqRWallFunction`, a zero
/// gradient, is not among them.
pub const KEQN_K_REFUSED_TYPES: &[&str] = &["kLowReWallFunction"];

/// SPEC-LIT §162.5 (T20-TRB-04b, R-K2): refuse a kEqn `k` whose patch types
/// name a [`KEQN_K_REFUSED_TYPES`] entry, the first in the map's order, by
/// patch and type. `source` names where the field came from (a `0/k` path or
/// the JSONC `patches[]`).
pub fn refuse_keqn_k_wall_types(k: &RawScalarField, source: &str) -> Result<()> {
    for (patch, spec) in &k.boundary {
        let t = spec.type_name.as_str();
        if KEQN_K_REFUSED_TYPES.contains(&t) {
            return Err(Error::Config(format!(
                "{source}: patch \"{patch}\" gives k {t}, a RAS wall function that sets k from \
                 a y+ law; kEqn's k is the subgrid energy, which vanishes at a resolved no-slip \
                 wall (SPEC-LIT 162.5). Use fixedValue 0 (resolved wall) or zeroGradient (with \
                 wernerWengleWallFunction on nut)"
            )));
        }
    }
    Ok(())
}

/// Which faces get which wall treatment - **one answer per field, from that
/// field's own patch types** (SPEC-LIT §15.5).
///
/// The two sets are genuinely different and deriving one from the other is a
/// physics bug in both directions:
///
/// * `nut = fixedValue 0` (or `nutLowReWallFunction`) with
///   `epsilon = epsilonWallFunction` is the correct low-Re setup with a
///   constrained wall cell. Deriving `nut`'s treatment from `epsilon`'s puts a
///   wall function on `nu_t` that the case explicitly refused, and
///   overpredicts the wall shear stress.
/// * `nut = nutkWallFunction` with `epsilon = fixedValue` is a perfectly legal
///   case. Deriving `nut`'s treatment from `epsilon`'s leaves the wall
///   function inert and underpredicts it.
///
/// Both give a plausible field, which is why neither is noticed.
#[derive(Debug, Clone, Default)]
pub struct WallFaces {
    /// From `epsilon`'s or `omega`'s own patch types: the faces whose
    /// wall-adjacent CELL is pinned to the near-wall relation.
    pub constrained_cells: Vec<bool>,
    /// From `nut`'s own patch types: the faces that get a wall value for
    /// `nu_t`. `nutLowReWallFunction` is not one of them - SPEC-LIT §15.2.
    pub nut: Vec<bool>,
}

impl WallFaces {
    /// Read both sets from the case's own field files.
    ///
    /// `nut` is optional because a case may not carry one. When it is absent
    /// there is no `nut` patch type to ask, so the dissipation field's answer
    /// is used - and a line is printed saying so, because that IS the
    /// derivation this type exists to prevent and it should not happen
    /// quietly.
    pub fn from_case(
        dissipation: &RawScalarField,
        nut: Option<&RawScalarField>,
        m: &HostMesh,
    ) -> Result<Self> {
        if let Some(raw) = nut {
            refuse_les_wall_models_under_ras(raw, m)?;
        }
        let constrained_cells = wall_cell_faces(dissipation, m)?;

        let nut = match nut {
            Some(raw) => nut_wall_faces(raw, m)?,
            None => {
                if constrained_cells.iter().any(|b| *b) {
                    crate::io::contract::warn_once(
                        "nut: no field file",
                        &format!(
                            "no `nut` field in the start time, so nu_t's wall treatment is \
                             being taken from `{}`'s patch types. Add a `nut` file to say \
                             what the wall should do (SPEC-LIT 15.5).",
                            dissipation.name
                        ),
                    );
                }
                constrained_cells.clone()
            }
        };

        Ok(Self {
            constrained_cells,
            nut,
        })
    }

    /// No wall functions anywhere - what a passive-scalar transport equation
    /// wants.
    pub fn none(n_boundary_faces: usize) -> Self {
        Self {
            constrained_cells: vec![false; n_boundary_faces],
            nut: vec![false; n_boundary_faces],
        }
    }
}

/// Per-face roughness for `nut`'s wall function - SPEC-LIT §15.3/§29.2.
///
/// Read from `nut`'s OWN patch entries, the same file [`WallFaces::nut`]
/// reads its flag from - never from another field's, for the SPEC-LIT §15.5
/// reason [`WallFaces`] documents. Every vector has `n_boundary_faces`
/// entries; a face that is not a rough wall function carries `Ks = 0`, which
/// is what makes `E_eff = E` there and the rough kernels collapse to the
/// smooth ones to round-off (the §22 gate).
#[derive(Debug, Clone)]
pub struct NutRoughness {
    /// True where the face's `nu_t` comes from the velocity-based `nutU`
    /// family rather than `nutk`'s `k`-based one (SPEC-LIT §15.1). Only
    /// meaningful where [`WallFaces::nut`] is also set for that face.
    pub u_based: Vec<bool>,
    /// Sand-grain height, m. Zero on every smooth face.
    pub ks: Vec<Scalar>,
    /// The roughness constant. Meaningful only where `ks > 0`; `0.5` is the
    /// SPEC-LIT §15.3 default for uniform sand, filled in here so a rough
    /// patch that omits `Cs` still gets it rather than a stray zero.
    pub cs: Vec<Scalar>,
    /// SPEC-LIT §120.9: which law of the wall the face's `nu_t` comes from
    /// beyond `u_based`'s two families. [`NutFamily::Standard`] on every face
    /// that is not one of the two atmospheric-family names.
    pub family: Vec<NutFamily>,
    /// SPEC-LIT §120.9: the family's one parameter - the roughness length
    /// `z0` (m) on a [`NutFamily::AtmRough`] face, the blend exponent `n` on
    /// a [`NutFamily::Blended`] face, zero on every other.
    pub par: Vec<Scalar>,
}

/// SPEC-LIT §120.9: the law of the wall a `nut` face asked for, beyond the
/// `k`-based/velocity-based split [`NutRoughness::u_based`] carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NutFamily {
    /// `nutk`, `nutU` and their rough forms (SPEC-LIT §6.4/§15).
    Standard,
    /// `nutkAtmRoughWallFunction`, (120.9g) - `k`-based, in `z0`.
    AtmRough,
    /// `nutUBlendedWallFunction`, (120.9h) - velocity-based.
    Blended,
}

impl NutRoughness {
    /// Every face smooth: `nu_t`'s own patch type still decides whether it
    /// gets a wall value at all, through [`WallFaces::nut`]; this only ever
    /// widens what a face already asked for.
    pub fn none(n_boundary_faces: usize) -> Self {
        Self {
            u_based: vec![false; n_boundary_faces],
            ks: vec![0.0; n_boundary_faces],
            cs: vec![0.5; n_boundary_faces],
            family: vec![NutFamily::Standard; n_boundary_faces],
            par: vec![0.0; n_boundary_faces],
        }
    }

    /// Read from `nut`'s own patch types, or [`Self::none`] when the case has
    /// no `nut` file - [`WallFaces::from_case`] already warns about that
    /// absence once, on the shared cause, so this does not warn again.
    pub fn from_case(nut: Option<&RawScalarField>, m: &HostMesh) -> Result<Self> {
        let Some(raw) = nut else {
            return Ok(Self::none(m.n_boundary_faces));
        };

        let mut u_based = vec![false; m.n_boundary_faces];
        let mut ks = vec![0.0 as Scalar; m.n_boundary_faces];
        let mut cs = vec![0.5 as Scalar; m.n_boundary_faces];
        let mut family = vec![NutFamily::Standard; m.n_boundary_faces];
        let mut par = vec![0.0 as Scalar; m.n_boundary_faces];

        for p in &m.patches {
            // SPEC-LIT §15.5: the topology decides first - a patch the mesh
            // fixes gets no `nut` wall face, so its entry is not read (a
            // rough name there needs no `Ks`, `z0` or valid `n`) and its
            // faces keep [`Self::none`]'s values.
            if topology_override(p.kind).is_some() {
                continue;
            }
            let Some(spec) = raw.spec(&p.name)? else {
                continue;
            };
            let kind = BcKind::from_name(&spec.type_name, &raw.name, &p.name)?;
            if !kind.is_nut_wall_function() {
                continue;
            }

            let u_flag = kind.is_nut_velocity_based();
            // A rough type without `Ks` is the §13.4 error its name promised:
            // discarding the roughness would make it a smooth wall wearing a
            // rough wall's name (SPEC-LIT §15.3).
            let (k_val, c_val) = if kind.is_nut_rough() {
                (
                    spec.required_number("Ks", &p.name, &spec.type_name)?,
                    spec.number("Cs", &p.name)?.unwrap_or(0.5),
                )
            } else {
                (0.0, 0.5)
            };

            // SPEC-LIT §120.9: the atmospheric family's one parameter per
            // face - `z0` for (120.9g), required and positive at every face;
            // `n` for (120.9h), 4 when absent and positive when given.
            let (fam, pars) = match kind {
                BcKind::NutkAtmRoughWallFunction => {
                    let base = format!("{}: boundaryField/{}", raw.name, p.name);
                    let Some(text) = spec.extra.get("z0") else {
                        return Err(Error::Field {
                            field: raw.name.clone(),
                            msg: format!(
                                "{base}/z0: nutkAtmRoughWallFunction needs the roughness \
                                 length `z0` (uniform or one per face) and the patch has \
                                 none (SPEC-LIT 120.9)"
                            ),
                        });
                    };
                    let z0 = atm_faces(text, "z0", p.size, &p.name, &raw.name)?;
                    if let Some((i, v)) = z0.iter().enumerate().find(|(_, v)| !(**v > 0.0)) {
                        return Err(Error::Field {
                            field: raw.name.clone(),
                            msg: format!(
                                "{base}/z0: face {i} has z0 = {v}; the roughness length \
                                 must be positive (SPEC-LIT 120.9)"
                            ),
                        });
                    }
                    (NutFamily::AtmRough, z0)
                }
                BcKind::NutUBlendedWallFunction => {
                    let nb = spec.number("n", &p.name)?.unwrap_or(4.0);
                    if !(nb > 0.0) || !nb.is_finite() {
                        return Err(Error::Field {
                            field: raw.name.clone(),
                            msg: format!(
                                "{}: boundaryField/{}/n: nutUBlendedWallFunction's blend \
                                 exponent is {nb}; it must be positive and finite \
                                 (SPEC-LIT 120.9)",
                                raw.name, p.name
                            ),
                        });
                    }
                    (NutFamily::Blended, vec![nb; p.size])
                }
                _ => (NutFamily::Standard, vec![0.0; p.size]),
            };

            for i in 0..p.size {
                u_based[p.start + i] = u_flag;
                ks[p.start + i] = k_val;
                cs[p.start + i] = c_val;
                family[p.start + i] = fam;
                par[p.start + i] = pars[i];
            }
        }

        Ok(Self { u_based, ks, cs, family, par })
    }
}

// ==========================================================================
//  SPEC-LIT §29.1: wallTreatment preset expansion (route a, OpenFOAM)
// ==========================================================================

/// SPEC-LIT §29.1 route (a): fill in the `wallTreatment` DEFAULT on every
/// wall patch `raw` left out entirely - "explicit per-field patch types
/// override per patch" means a patch [`RawScalarField::spec`] already finds
/// (exact key or matching pattern) is untouched, since that is by
/// construction the more specific of the two. Only `nut`/`k`/`epsilon`/
/// `omega`/`T` have a preset row; `field` naming anything else is a no-op.
///
/// The synthesised entry carries no `value`. Every wall-FUNCTION [`BcKind`]
/// this can produce falls back to the wall cell's own internal value when
/// `value` is empty (see [`scalar_patch`]), the same default an explicit
/// entry with no `value` would get - except `epsilon`'s `lowRe` completion,
/// `fixedValue`, which is a plain Dirichlet condition and therefore falls
/// back to a literal `0` instead (SPEC-LIT §33.2's homogeneous Dirichlet on
/// `epsilon_tilde` - see [`crate::io::case::WallTreatment::epsilon_type`]).
pub fn apply_wall_treatment_defaults(
    raw: &mut RawScalarField,
    field: &str,
    m: &HostMesh,
    treatment: crate::io::case::WallTreatment,
    roughness: Option<crate::io::case::Roughness>,
) -> Result<()> {
    use crate::io::case::WallTreatment;

    let type_name = match field {
        "nut" => treatment.nut_type(),
        "k" => treatment.k_type(),
        "epsilon" => treatment.epsilon_type(),
        "omega" => treatment.omega_type(),
        "T" => match treatment.thermal_type() {
            Some(t) => t,
            // SPEC-LIT §29.3: `lowRe` pins the molecular resistance the
            // resolved mesh already provides - nothing to default here.
            None => return Ok(()),
        },
        _ => return Ok(()),
    };

    for p in &m.patches {
        if p.kind != PatchKind::Wall {
            continue;
        }
        if raw.spec(&p.name)?.is_some() {
            continue;
        }

        let mut s = PatchFieldSpec {
            type_name: type_name.to_string(),
            ..Default::default()
        };
        if field == "nut" && treatment == WallTreatment::Rough {
            if let Some(r) = roughness {
                s.extra.insert("Ks".to_string(), r.ks.to_string());
                s.extra.insert("Cs".to_string(), r.cs.to_string());
            }
        }
        raw.boundary.insert(p.name.clone(), s);
    }

    Ok(())
}

/// [`apply_wall_treatment_defaults`]'s LES twin - SPEC-LIT §30.1.
///
/// An LES has no `k`/`epsilon`/`omega` fields for a preset to complete, so
/// this only ever fills in `nut` (`field` naming anything else is a no-op,
/// same convention as the RAS function). `treatment.les_nut_type()` is what
/// does the remapping - `standard`/`spalding` both become
/// `wernerWengleWallFunction`, `lowRe` stays `nutLowReWallFunction`, and
/// `rough` is the §13.4 error `les_nut_type` already names, propagated
/// unchanged so a case that asks for a rough LES wall gets told THERE,
/// rather than this function inventing a silent fallback of its own.
pub fn apply_les_wall_treatment_defaults(
    raw: &mut RawScalarField,
    field: &str,
    m: &HostMesh,
    treatment: crate::io::case::WallTreatment,
) -> Result<()> {
    if field != "nut" {
        return Ok(());
    }
    let type_name = treatment.les_nut_type()?;

    for p in &m.patches {
        if p.kind != PatchKind::Wall {
            continue;
        }
        if raw.spec(&p.name)?.is_some() {
            continue;
        }
        raw.boundary.insert(
            p.name.clone(),
            PatchFieldSpec {
                type_name: type_name.to_string(),
                ..Default::default()
            },
        );
    }

    Ok(())
}

// ==========================================================================
//  SPEC-LIT §29.1 point 3: the wall-row consistency contract
// ==========================================================================

/// Whether a field's OWN patch type declares "the wall model constrains this
/// cell" (`Full`) or "the mesh resolves the sublayer, no wall model"
/// (`LowRe`). There is no third variant here - `None` (see the `family_of`
/// functions below) is not a third family, it is "this field has no opinion"
/// (a plain `fixedValue`, an inlet condition reused unchanged on a wall...),
/// and SPEC-LIT §15.5 is explicit that the fields are independent: a field
/// with no opinion never conflicts with one that has one. This check only
/// catches two fields that DO both have an opinion and disagree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WallRowFamily {
    Full,
    LowRe,
}

fn nut_family(k: BcKind) -> Option<WallRowFamily> {
    if k.is_nut_wall_function() {
        Some(WallRowFamily::Full)
    } else if k.is_nut_low_re() {
        Some(WallRowFamily::LowRe)
    } else {
        None
    }
}

fn k_family(k: BcKind) -> Option<WallRowFamily> {
    match k {
        BcKind::KqRWallFunction => Some(WallRowFamily::Full),
        BcKind::KLowReWallFunction => Some(WallRowFamily::LowRe),
        _ => None,
    }
}

/// `epsilon`'s and `omega`'s own patch types can only ever DECLARE `Full`
/// (`epsilonWallFunction`/`omegaWallFunction` - SPEC-LIT §6.4); there is no
/// distinct low-Re-NAMED condition for either. SPEC-LIT §29.1's `lowRe` row
/// completes `omega` with plain `zeroGradient` and `epsilon` with plain
/// `fixedValue` (0 - SPEC-LIT §33.2's homogeneous Dirichlet), and EITHER
/// reads as "no opinion" here, not a second family: `constrains_wall_cell`
/// is false for both, exactly as it is for `zeroGradient` - a `lowRe` row's
/// `epsilon` never conflicts with another field's `Full` opinion, it simply
/// never has one of its own to conflict with.
fn eps_omega_family(k: BcKind) -> Option<WallRowFamily> {
    if k.constrains_wall_cell() {
        Some(WallRowFamily::Full)
    } else {
        None
    }
}

/// A human name for the `BcKind`s the wall-row check talks about, for its
/// diagnostics - and for writing a `-permissive` substitution back into a
/// [`PatchFieldSpec::type_name`].
pub fn bc_kind_name(k: BcKind) -> &'static str {
    match k {
        BcKind::NutkWallFunction => "nutkWallFunction",
        BcKind::NutUWallFunction => "nutUWallFunction",
        BcKind::NutkRoughWallFunction => "nutkRoughWallFunction",
        BcKind::NutURoughWallFunction => "nutURoughWallFunction",
        BcKind::NutkAtmRoughWallFunction => "nutkAtmRoughWallFunction",
        BcKind::NutUBlendedWallFunction => "nutUBlendedWallFunction",
        BcKind::NutLowReWallFunction => "nutLowReWallFunction",
        BcKind::KqRWallFunction => "kqRWallFunction",
        BcKind::KLowReWallFunction => "kLowReWallFunction",
        BcKind::EpsilonWallFunction => "epsilonWallFunction",
        BcKind::OmegaWallFunction => "omegaWallFunction",
        BcKind::ZeroGradient => "zeroGradient",
        BcKind::FixedValue => "fixedValue",
        BcKind::Calculated => "calculated",
        BcKind::DirectionMixed => "directionMixed",
        // SPEC-LIT 120.6: the Outlets II family.
        BcKind::FixedMean => "fixedMean",
        BcKind::FixedMeanOutletInlet => "fixedMeanOutletInlet",
        BcKind::FixedFluxExtrapolatedPressure => "fixedFluxExtrapolatedPressure",
        BcKind::OutletMappedUniformInlet => "outletMappedUniformInlet",
        BcKind::MatchedFlowRateOutletVelocity => "matchedFlowRateOutletVelocity",
        _ => "(other)",
    }
}

/// The type name `field` would need for `family` - SPEC-LIT §29.1's table,
/// restricted to the fields this check covers.
fn completion_for(field: &str, family: WallRowFamily) -> &'static str {
    match (field, family) {
        ("nut", WallRowFamily::Full) => "nutkWallFunction",
        ("nut", WallRowFamily::LowRe) => "nutLowReWallFunction",
        ("k", WallRowFamily::Full) => "kqRWallFunction",
        ("k", WallRowFamily::LowRe) => "kLowReWallFunction",
        ("epsilon", WallRowFamily::Full) => "epsilonWallFunction",
        // SPEC-LIT §33.2: `fixedValue` (0 by construction - see
        // `WallTreatment::epsilon_type`'s own doc), not `zeroGradient`.
        ("epsilon", WallRowFamily::LowRe) => "fixedValue",
        ("omega", WallRowFamily::Full) => "omegaWallFunction",
        ("omega", WallRowFamily::LowRe) => "zeroGradient",
        _ => "zeroGradient",
    }
}

fn family_kind(field: &str, family: WallRowFamily) -> BcKind {
    match (field, family) {
        ("nut", WallRowFamily::Full) => BcKind::NutkWallFunction,
        ("nut", WallRowFamily::LowRe) => BcKind::NutLowReWallFunction,
        ("k", WallRowFamily::Full) => BcKind::KqRWallFunction,
        ("k", WallRowFamily::LowRe) => BcKind::KLowReWallFunction,
        ("epsilon", WallRowFamily::Full) => BcKind::EpsilonWallFunction,
        ("epsilon", WallRowFamily::LowRe) => BcKind::FixedValue,
        ("omega", WallRowFamily::Full) => BcKind::OmegaWallFunction,
        _ => BcKind::ZeroGradient,
    }
}

/// One wall patch's four turbulence-field patch types, as resolved from
/// whichever route selected them (an explicit per-field entry, a per-patch
/// `treatment` override, or a case-level `wallTreatment` preset). `None`
/// where the case does not solve that field at all - `omega` under
/// k-epsilon, say; a model that solves neither has nothing for this check to
/// disagree about.
#[derive(Debug, Clone, Copy, Default)]
pub struct WallRow {
    pub nut: Option<BcKind>,
    pub k: Option<BcKind>,
    pub epsilon: Option<BcKind>,
    pub omega: Option<BcKind>,
}

impl WallRow {
    fn entries(self) -> [(&'static str, Option<BcKind>, fn(BcKind) -> Option<WallRowFamily>); 4] {
        [
            ("nut", self.nut, nut_family as fn(BcKind) -> Option<WallRowFamily>),
            ("k", self.k, k_family),
            ("epsilon", self.epsilon, eps_omega_family),
            ("omega", self.omega, eps_omega_family),
        ]
    }
}

/// SPEC-LIT §29.1 point 3, the consistency contract: whatever route selected
/// them, the four per-field types on one wall patch must belong to one row of
/// the §29.1 table (`nut` may be any of `nutk`/`nutU`/`rough` in the shared
/// "full" row). A mixed row is a §13.4 error naming the patch, the offending
/// pair and the consistent completions; `-permissive` substitutes the row
/// implied by the field that spoke first, in `nut`/`k`/`epsilon`/`omega`
/// order (`nut`'s own choice, in the common case where `nut` has one), and
/// prints the substitution.
///
/// Returns the row unchanged where it was already consistent (the common
/// case, since every preset-expanded row is consistent by construction); the
/// corrected row otherwise, under `-permissive`.
/// [`validate_wall_row`] for the OpenFOAM-directory route.
///
/// The JSONC path runs the SPEC-LIT §29.1 consistency contract during
/// lowering; a case read from `0/` field files must meet the same contract,
/// or the contradiction the contract exists for (`nutLowReWallFunction` on
/// `nut` with `epsilonWallFunction` on `epsilon`) runs silently - which is
/// exactly how it shipped the first time, caught by a supervisor functional
/// check rather than by the test suite. Builds each WALL patch's row from
/// the raw fields' own patch types, validates it, and writes a
/// `-permissive` correction back into the raw specs so the corrected type
/// is what the solver actually assembles.
///
/// Fields the case does not carry are `None` and take no part - a k-epsilon
/// case has nothing to say about `omega`.
pub fn validate_wall_rows(
    patches: &[crate::mesh::PatchInfo],
    mut nut: Option<&mut RawScalarField>,
    mut k: Option<&mut RawScalarField>,
    mut epsilon: Option<&mut RawScalarField>,
    mut omega: Option<&mut RawScalarField>,
) -> Result<()> {
    use crate::mesh::PatchKind;

    for p in patches {
        if p.kind != PatchKind::Wall {
            continue;
        }
        let pname = p.name.as_str();

        let kind_of = |f: &Option<&mut RawScalarField>, field: &str| -> Result<Option<BcKind>> {
            match f {
                Some(rf) => match rf.boundary.get(pname) {
                    Some(spec) => Ok(Some(BcKind::from_name(&spec.type_name, field, pname)?)),
                    None => Ok(None),
                },
                None => Ok(None),
            }
        };

        let row = WallRow {
            nut: kind_of(&nut, "nut")?,
            k: kind_of(&k, "k")?,
            epsilon: kind_of(&epsilon, "epsilon")?,
            omega: kind_of(&omega, "omega")?,
        };
        let corrected = validate_wall_row(pname, row)?;

        let write_back =
            |f: &mut Option<&mut RawScalarField>, before: Option<BcKind>, after: Option<BcKind>| {
                if before == after {
                    return;
                }
                if let (Some(rf), Some(kk)) = (f.as_deref_mut(), after) {
                    if let Some(spec) = rf.boundary.get_mut(pname) {
                        spec.type_name = bc_kind_name(kk).to_string();
                    }
                }
            };
        write_back(&mut nut, row.nut, corrected.nut);
        write_back(&mut k, row.k, corrected.k);
        write_back(&mut epsilon, row.epsilon, corrected.epsilon);
        write_back(&mut omega, row.omega, corrected.omega);
    }
    Ok(())
}

pub fn validate_wall_row(patch: &str, row: WallRow) -> Result<WallRow> {
    let entries = row.entries();

    // The reference family: the first field, in nut/k/epsilon/omega order,
    // that actually declares one. Nothing declaring one means this patch is
    // not participating in the wall-function family at all, as far as this
    // check is concerned.
    let mut reference: Option<(&'static str, WallRowFamily)> = None;
    for (name, kind, family_of) in entries {
        if let Some(f) = kind.and_then(family_of) {
            reference = Some((name, f));
            break;
        }
    }
    let Some((reference_field, reference_family)) = reference else {
        return Ok(row);
    };

    // The first OTHER field that disagrees with the reference.
    let mut offender: Option<(&'static str, BcKind)> = None;
    for (name, kind, family_of) in entries {
        if name == reference_field {
            continue;
        }
        if let Some(k) = kind {
            if family_of(k).is_some_and(|f| f != reference_family) {
                offender = Some((name, k));
                break;
            }
        }
    }
    let Some((offender_field, offender_kind)) = offender else {
        return Ok(row);
    };

    let reference_kind = match reference_field {
        "nut" => row.nut,
        "k" => row.k,
        "epsilon" => row.epsilon,
        _ => row.omega,
    }
    .expect("the reference field carries the family it just supplied");

    let opposite = match reference_family {
        WallRowFamily::Full => WallRowFamily::LowRe,
        WallRowFamily::LowRe => WallRowFamily::Full,
    };
    let setting = format!("wall consistency/{patch}");
    let value = format!(
        "{reference_field} = {} vs {offender_field} = {}",
        bc_kind_name(reference_kind),
        bc_kind_name(offender_kind)
    );
    let completions = format!(
        "set {offender_field} to {} to match {reference_field}, or set {reference_field} to {} \
         to match {offender_field}",
        completion_for(offender_field, reference_family),
        completion_for(reference_field, opposite),
    );

    if !crate::io::contract::permissive() {
        return Err(Error::Config(format!(
            "{setting}: {value} is not one row of SPEC-LIT 29.1's wall-treatment table \
             ({completions})\n  (run with -permissive to substitute the row implied by \
             {reference_field} and continue)"
        )));
    }

    let corrected = family_kind(offender_field, reference_family);
    crate::io::contract::warn_once(
        &setting,
        &format!(
            "-permissive: {setting}: {value} is not one row of SPEC-LIT 29.1's wall-treatment \
             table; substituting {offender_field} = {} (the row implied by {reference_field})",
            bc_kind_name(corrected)
        ),
    );

    let mut out = row;
    match offender_field {
        "nut" => out.nut = Some(corrected),
        "k" => out.k = Some(corrected),
        "epsilon" => out.epsilon = Some(corrected),
        "omega" => out.omega = Some(corrected),
        _ => {}
    }
    Ok(out)
}

/// The wall constants a model needs, from the parsed case.
///
/// `kappa`, `E`, `Cmu`, `beta1` and the derived `y_plus_lam` are
/// already one struct by the time [`crate::io::case`] has read them, so this
/// is a copy. It exists so a driver names its intent rather than reaching into
/// the controls struct, and so the two can diverge later without touching
/// every driver.
pub fn wall_coeffs_from_case(
    w: &crate::io::case::WallFunctionCoeffs,
) -> crate::io::case::WallFunctionCoeffs {
    w.clone()
}

// ==========================================================================
//  Flux
// ==========================================================================

/// Build the face flux from the cell velocity: `phi_f = interpolate(U)_f . Sf`.
///
/// The fallback for a case with no `phi` file. It is a *starting* flux, not a
/// conservative one: linear interpolation of a cell velocity does not satisfy
/// `sum_f phi_f = 0` per cell, and it will not until either a pressure
/// correction or the potential-flow solve in [`crate::potential_flow`] has
/// run. [`max_div_phi`] is there to say how far off it is; on a real case
/// expect something like 1e-2, not 1e-15.
///
/// Done on the host because it runs once, before the time loop.
pub fn compute_phi_from_u(
    gpu: &Gpu,
    phi: &mut crate::field::GpuSurfaceScalarField,
    u: &GpuVectorField,
    m: &HostMesh,
) -> Result<()> {
    let uc = gpu.download(&u.f)?;
    let ub = gpu.download(&u.bf)?;

    let mut internal = vec![0.0 as Scalar; m.n_internal_faces];
    for f in 0..m.n_internal_faces {
        let o = m.owner[f] as usize;
        let n = m.neighbour[f] as usize;
        let w = m.weights[f];
        let uf = uc[o] * w + uc[n] * (1.0 - w);
        internal[f] = uf.dot(m.sf[f]);
    }

    let mut boundary = vec![0.0 as Scalar; m.n_boundary_faces];
    for bf in 0..m.n_boundary_faces {
        boundary[bf] = ub[bf].dot(m.b_sf[bf]);
    }

    gpu.write(&mut phi.f, &internal)?;
    gpu.write(&mut phi.bf, &boundary)?;
    Ok(())
}

/// Copy the conservative face flux back into a case field for writing.
///
/// Unlike [`harvest_scalar_field`] this INVENTS the boundary entries, because
/// `phi` has none to inherit: it is not a field the case supplies, it is the
/// one the pressure equation produces. Every patch gets an explicit entry, so
/// the file names every patch and can be read back as the start time of
/// another run.
///
/// *DESIGN.* An `empty` patch is written as `empty`, which carries no `value`.
/// Its flux is identically zero - `Sf` there has no component the 2-D solution
/// resolves - so nothing is lost, and an `empty` patch carrying a `calculated`
/// face value is not a file another tool would accept. Every other patch is
/// `calculated` with its face values, cyclic patches included: a cyclic couple
/// carries real flux and dropping it would defeat the round trip.
///
/// The result satisfies `Σ_f (±phi_f) = 0` per cell to whatever accuracy the
/// last pressure solve reached, which is the property a restart needs and
/// neither `interpolate(U)·Sf` nor a potential-flow seed has - SPEC-LIT §5.1.
pub fn harvest_surface_scalar_field(
    gpu: &Gpu,
    out: &mut RawScalarField,
    phi: &crate::field::GpuSurfaceScalarField,
    m: &HostMesh,
) -> Result<()> {
    place_surface_scalar_field(out, gpu.download(&phi.f)?, &gpu.download(&phi.bf)?, m);
    Ok(())
}

/// The part of [`harvest_surface_scalar_field`] after the copy.
pub fn place_surface_scalar_field(out: &mut RawScalarField, faces: Vec<Scalar>, bvals: &[Scalar], m: &HostMesh) {
    out.internal = faces;

    // Written fresh every time: a stale entry from a previous harvest would
    // survive into a file whose mesh had changed under it.
    out.boundary.clear();
    out.boundary_patterns.clear();

    for p in &m.patches {
        let mut spec = PatchFieldSpec::default();
        if p.kind == PatchKind::Empty {
            spec.type_name = "empty".to_string();
        } else {
            spec.type_name = "calculated".to_string();
            spec.value = bvals
                .get(p.start..p.start + p.size)
                .map(<[Scalar]>::to_vec)
                .unwrap_or_default();
        }
        out.boundary.insert(p.name.clone(), spec);
    }

    // m^3/s: a VOLUMETRIC flux, because this solver's momentum equation is the
    // incompressible one and `phi` never carries a density.
    if out.dimensions.is_empty() {
        out.dimensions = "[0 3 -1 0 0 0 0]".to_string();
    }
}

/// The worst continuity error in the mesh, read back from the device.
///
/// See [`max_div_phi_host`] for why this number matters.
pub fn max_div_phi(
    gpu: &Gpu,
    phi: &crate::field::GpuSurfaceScalarField,
    m: &HostMesh,
) -> Result<Scalar> {
    let internal = gpu.download(&phi.f)?;
    let boundary = gpu.download(&phi.bf)?;
    Ok(max_div_phi_host(&internal, &boundary, m))
}

/// Recompute the `inletOutlet` value fraction from the current face flux.
///
/// `inletOutlet` is Dirichlet where the flow comes IN and zero-gradient where
/// it goes out - which is the only stable thing to do at an open boundary,
/// since prescribing a value on outflow fights the interior solution. The
/// switch is the sign of the face flux, so it has to be redone whenever the
/// flux changes.
///
/// The convention: `phi_b` is positive OUT of the domain, so inflow is
/// `phi_b < 0`. A face with exactly zero flux is treated as outflow, which
/// leaves it zero-gradient and lets the interior decide.
///
/// SPEC-LIT 120.4, (120.4a): `outletInlet` rides the same call with the REVERSE
/// switch, `fr = 1` where `phi_b > 0` strictly - so every driver that
/// refreshes `inletOutlet` refreshes `outletInlet` with it, and it runs
/// wherever `inletOutlet` runs.
///
/// Host-side, for setup. The in-loop version is
/// [`crate::field_ops::update_inlet_outlet`], which is a kernel.
pub fn update_inlet_outlet(
    gpu: &Gpu,
    f: &mut GpuScalarField,
    phi: &crate::field::GpuSurfaceScalarField,
    m: &HostMesh,
) -> Result<()> {
    let kinds = gpu.download(&f.bc_kind)?;
    let phib = gpu.download(&phi.bf)?;
    let mut fr = gpu.download(&f.fr)?;

    for bf in 0..m.n_boundary_faces {
        // The whole flux-switched block, not just `inletOutlet`: the
        // turbulence inlets and `pressureInletOutletVelocity` switch on the
        // same test and differ only in the value they switch TO.
        if (crate::field::FLUX_SWITCHED_FIRST..=crate::field::FLUX_SWITCHED_LAST)
            .contains(&kinds[bf])
        {
            fr[bf] = if phib[bf] < 0.0 { 1.0 } else { 0.0 };
        } else if kinds[bf] == crate::field::BcKind::OutletInlet as crate::Label {
            // SPEC-LIT 120.4, (120.4a): the REVERSE switch, outflow fixed at
            // `outletValue`, `phi_b > 0` strictly - zero flux stays
            // zero-gradient under both conditions.
            fr[bf] = if phib[bf] > 0.0 { 1.0 } else { 0.0 };
        } else if (crate::field::BcKind::PressureDirectedInletOutletVelocity as crate::Label
            ..=crate::field::BcKind::PressureInletOutletParSlipVelocity as crate::Label)
            .contains(&kinds[bf])
        {
            // SPEC-LIT 120.5, (120.5h)/(120.5i): `pressureDirectedInletOutletVelocity`
            // and `pressureInletOutletParSlipVelocity` switch like the
            // block - Dirichlet where the flux comes IN, `phi_b < 0`
            // strictly, zero-gradient where it goes out. The in-loop kernel
            // `fldInletOutletFraction` tests the same two kinds.
            fr[bf] = if phib[bf] < 0.0 { 1.0 } else { 0.0 };
        }
    }

    gpu.write(&mut f.fr, &fr)
}

// ==========================================================================
//  Flux diagnostics
// ==========================================================================

/// The worst continuity error in the mesh: `max_P |sum_f (+/-) phi_f|`.
///
/// A discretely conservative flux field satisfies `sum_f (+/-) phi_f = 0` in
/// every cell, exactly, to round-off. It is not enough for it to be *close*:
/// the pressure equation is `div(rAUf grad p) = div(phiHbyA)`, so whatever
/// this number is becomes a spurious source that the pressure solve then
/// faithfully propagates through the whole domain.
///
/// The sign convention is the one the mesh carries: a face's `phi` points from
/// its owner to its neighbour, so it leaves the owner and enters the
/// neighbour. Boundary faces always point out of the domain.
///
/// Absolute, not normalised - the caller knows the flux scale of its own
/// problem and a relative measure here would hide a small-velocity case.
pub fn max_div_phi_host(internal: &[Scalar], boundary: &[Scalar], m: &HostMesh) -> Scalar {
    let mut div = vec![0.0 as Scalar; m.n_cells];

    for f in 0..m.n_internal_faces.min(internal.len()) {
        let o = m.owner[f] as usize;
        let n = m.neighbour[f] as usize;
        div[o] += internal[f];
        div[n] -= internal[f];
    }

    for bf in 0..m.n_boundary_faces.min(boundary.len()) {
        let c = m.b_face_cells[bf] as usize;
        div[c] += boundary[bf];
    }

    div.iter().fold(0.0 as Scalar, |a, d| a.max(d.abs()))
}

// ==========================================================================
//  Tests
// ==========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::PatchInfo;

    /// Two cells, two boundary patches of one face each.
    fn mesh() -> HostMesh {
        HostMesh {
            n_cells: 2,
            n_internal_faces: 1,
            n_boundary_faces: 2,
            owner: vec![0],
            neighbour: vec![1],
            b_face_cells: vec![0, 1],
            patches: vec![
                PatchInfo {
                    name: "inlet".into(),
                    type_name: "patch".into(),
                    kind: PatchKind::Generic,
                    start: 0,
                    size: 1,
                    nbr_patch: None,
                },
                PatchInfo {
                    name: "front".into(),
                    type_name: "empty".into(),
                    kind: PatchKind::Empty,
                    start: 1,
                    size: 1,
                    nbr_patch: None,
                },
            ],
            ..Default::default()
        }
    }

    fn spec(t: &str) -> PatchFieldSpec {
        PatchFieldSpec {
            type_name: t.into(),
            ..Default::default()
        }
    }

    /// The two-cell mesh with real face areas, for the conditions that need
    /// a normal or a patch area. `inlet` faces -x, `front` faces +x.
    fn mesh_with_areas() -> HostMesh {
        let mut m = mesh();
        m.b_sf = vec![Vec3::new(-2.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0)];
        m
    }

    fn scalar_field(patch: &str, s: PatchFieldSpec) -> RawScalarField {
        let mut raw = RawScalarField {
            name: "psi".into(),
            ..Default::default()
        };
        raw.boundary.insert(patch.into(), s);
        raw
    }

    fn vector_field(patch: &str, s: PatchFieldSpec) -> RawVectorField {
        let mut raw = RawVectorField {
            name: "U".into(),
            ..Default::default()
        };
        raw.boundary.insert(patch.into(), s);
        raw
    }

    // ------------------------------------------------------------------
    //  SPEC-LIT 13.4 - an unrecognised name is an error, not a Dirichlet
    // ------------------------------------------------------------------

    /// The failure this whole task exists to remove: `garbageBC` used to run
    /// to completion, as a hard Dirichlet at whatever `value` held, and give
    /// a field indistinguishable from a real one.
    #[test]
    fn an_unrecognised_bc_name_is_an_error_that_names_it() {
        let _guard = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);

        let mut sp = spec("garbageBC");
        sp.value = vec![1.0];
        let raw = scalar_field("inlet", sp);

        let e = scalar_boundary(&raw, &mesh(), &[0.0, 0.0])
            .expect_err("an unknown boundary condition must not run");
        let msg = e.to_string();
        assert!(msg.contains("garbageBC"), "{msg}");
        assert!(msg.contains("inlet"), "{msg}");
        // The menu, so the user can fix it without reading the source.
        assert!(msg.contains("zeroGradient"), "{msg}");
    }

    /// Every name the reader claims to implement must reach a DIFFERENT
    /// condition from the silent-Dirichlet fallback it used to get.
    #[test]
    fn every_bc_name_round_trips_to_the_condition_it_names() {
        use crate::field::IMPLEMENTED_BC_NAMES;

        for name in IMPLEMENTED_BC_NAMES {
            // SPEC-LIT 39.3: the two contact-angle spellings are legal on the
            // PHASE FRACTION and refused anywhere else, because nothing but
            // `crate::vof` rewrites the gradient they are defined by. So the
            // round trip is asked of them on the field they belong to - and
            // the refusal on any other field is its own test,
            // `field::tests::a_contact_angle_belongs_on_a_phase_fraction_and_nowhere_else`.
            //
            // SPEC-LIT 47.9 extends the same rule once more: the two conjugate
            // interface spellings are legal on the TEMPERATURE and refused
            // anywhere else, because nothing but `crate::cht` rewrites the
            // triple they are defined by. Their refusal on any other field is
            // `cht::tests::a_coupled_temperature_on_any_other_field_is_an_error_naming_t`.
            let field = if name.ends_with("AlphaContactAngle") {
                "alpha.water"
            } else if matches!(
                *name,
                "coupledTemperature"
                    | "thermalContactResistance"
                    // SPEC-LIT 50.8 extends the same rule a third time: the
                    // surface-to-surface radiating wall is legal on the
                    // TEMPERATURE and refused anywhere else, because nothing
                    // but `crate::s2s` rewrites the triple it is defined by.
                    // Its refusal on any other field is
                    // `s2s::tests::a_radiating_wall_belongs_on_a_temperature_and_nowhere_else`.
                    | "greyDiffusiveRadiationViewFactor"
                    | "s2sWall"
            ) {
                "T"
            } else if matches!(
                *name,
                // SPEC-LIT 52.5/53.3 extend the same rule to the PRESSURE:
                // a fan curve and a porous jump are legal on `p` and refused
                // anywhere else, because nothing but `crate::fan` rewrites the
                // triple they are defined by. Their refusal on any other field
                // is `fan::tests::a_fan_condition_on_a_field_that_is_not_the_pressure_is_refused_by_name`.
                "fanPressure" | "fan" | "porousJumpPressure" | "porousBafflePressure"
                    // SPEC-LIT 120.2: so are the two cyclic jumps, whose
                    // refusal on any other field is in tests/bc_cyclic_jump.rs.
                    | "fixedJump"
                    | "uniformJump"
            ) {
                "p"
            } else {
                "psi"
            };
            let k = BcKind::from_name(name, field, "inlet")
                .unwrap_or_else(|e| panic!("{name} is on the menu but rejected: {e}"));

            // The one thing that must never happen: a name on the menu
            // mapping to `Calculated` unless it IS `calculated`.
            if *name != "calculated" {
                assert_ne!(
                    k,
                    BcKind::Calculated,
                    "{name} still falls through to the silent Dirichlet"
                );
            }
        }

        // And the mappings that carry physics, spelled out.
        let k = |n: &str| BcKind::from_name(n, "psi", "p").expect("known");
        assert_eq!(k("calculated"), BcKind::Calculated);
        assert_eq!(k("zeroGradient"), BcKind::ZeroGradient);
        assert_eq!(k("noSlip"), BcKind::FixedValue);
        assert_eq!(
            k("turbulentIntensityKineticEnergyInlet"),
            BcKind::TurbulentIntensityKineticEnergyInlet
        );
        assert_eq!(k("fixedFluxPressure"), BcKind::FixedFluxPressure);
        assert_eq!(k("totalPressure"), BcKind::TotalPressure);
        assert_eq!(k("movingWallVelocity"), BcKind::MovingWallVelocity);
        assert_eq!(k("flowRateInletVelocity"), BcKind::FlowRateInletVelocity);
        assert_eq!(k("nutLowReWallFunction"), BcKind::NutLowReWallFunction);
        assert_eq!(k("thermalWallFunction"), BcKind::ThermalWallFunction);
        assert_eq!(k("fixedFluxTemperature"), BcKind::FixedFluxTemperature);
        assert_eq!(
            BcKind::from_name("constantAlphaContactAngle", "alpha.water", "walls")
                .expect("known"),
            BcKind::ContactAngle
        );
        assert_eq!(
            BcKind::from_name("dynamicAlphaContactAngle", "alpha.water", "walls")
                .expect("known"),
            BcKind::ContactAngle
        );
    }

    /// SPEC-LIT §29.3: OpenFOAM's `alphat` name for the Jayatilleke wall
    /// function is accepted as an alias for `thermalWallFunction`, not
    /// rejected - and the substitution is reported through `warn_once`,
    /// never silently.
    #[test]
    fn the_alphat_jayatilleke_name_is_accepted_as_an_alias_and_reported() {
        let k = BcKind::from_name(
            "compressible::alphatJayatillekeWallFunction",
            "T",
            "wall4",
        )
        .expect("the alias must be accepted, not rejected");
        assert_eq!(k, BcKind::ThermalWallFunction);
    }

    // ------------------------------------------------------------------
    //  The derived conditions
    // ------------------------------------------------------------------

    /// `k = 3/2 (I |U|)^2`, and flux-switched so an outflow is zero-gradient.
    #[test]
    fn turbulence_intensity_inlet_is_three_halves_i_u_squared() {
        let mut sp = spec("turbulentIntensityKineticEnergyInlet");
        sp.extra.insert("turbulentIntensity".into(), "0.05".into());
        let raw = scalar_field("inlet", sp);

        let u_b = [Vec3::new(10.0, 0.0, 0.0), Vec3::ZERO];
        let b = scalar_boundary_with(
            &raw,
            &mesh_with_areas(),
            &[0.0, 0.0],
            BcInputs {
                u_b: Some(&u_b),
                ..Default::default()
            },
        )
        .expect("builds");

        let want = 1.5 * (0.05 * 10.0f64 as Scalar).powi(2);
        assert!((b.ref_value[0] - want).abs() < 1e-12, "{}", b.ref_value[0]);
        assert_eq!(b.kind[0], BcKind::TurbulentIntensityKineticEnergyInlet as Label);
        assert!(BcKind::TurbulentIntensityKineticEnergyInlet.is_flux_switched());
    }

    /// Without a `turbulentIntensity` entry the condition is not defined, and
    /// defaulting it would put an invented turbulence level on the inlet.
    #[test]
    fn a_turbulence_inlet_without_its_entry_is_an_error() {
        let raw = scalar_field("inlet", spec("turbulentIntensityKineticEnergyInlet"));
        let u_b = [Vec3::new(10.0, 0.0, 0.0), Vec3::ZERO];
        assert!(scalar_boundary_with(
            &raw,
            &mesh_with_areas(),
            &[0.0, 0.0],
            BcInputs {
                u_b: Some(&u_b),
                ..Default::default()
            },
        )
        .is_err());
    }

    /// `epsilon = C_mu^{3/4} k^{3/2}/L`, with the CASE's C_mu - SPEC-LIT 15.6.
    #[test]
    fn mixing_length_inlet_uses_the_cases_cmu() {
        let mut sp = spec("turbulentMixingLengthDissipationRateInlet");
        sp.extra.insert("mixingLength".into(), "0.01".into());
        let raw = scalar_field("inlet", sp);

        let k_b = [0.375 as Scalar, 0.0];
        let build = |cmu: Scalar| {
            scalar_boundary_with(
                &raw,
                &mesh_with_areas(),
                &[0.0, 0.0],
                BcInputs {
                    k_b: Some(&k_b),
                    cmu: Some(cmu),
                    ..Default::default()
                },
            )
            .expect("builds")
            .ref_value[0]
        };

        let want = (0.09 as Scalar).powf(0.75) * 0.375 * (0.375 as Scalar).sqrt() / 0.01;
        assert!((build(0.09) - want).abs() < 1e-10);
        // A case that overrides C_mu must move this too.
        assert!(build(0.12) > build(0.09));
    }

    /// `U = -n Q/A`.
    #[test]
    fn flow_rate_inlet_carries_the_prescribed_volume_flux() {
        let mut sp = spec("flowRateInletVelocity");
        sp.extra.insert("volumetricFlowRate".into(), "0.5".into());
        let raw = vector_field("inlet", sp);

        let m = mesh_with_areas();
        let b = vector_boundary(&raw, &m, &[Vec3::ZERO, Vec3::ZERO]).expect("builds");

        // |Sf| = 2, n = (-1,0,0), so U = -n Q/A = (+0.25, 0, 0): into the
        // domain through a patch whose outward normal is -x.
        assert!((b.ref_value[0].x - 0.25).abs() < 1e-12, "{:?}", b.ref_value[0]);
        assert_eq!(b.fr[0], 1.0);
        // The flux it actually carries is Q, inward.
        let flux = b.value[0].dot(m.b_sf[0]);
        assert!((flux + 0.5).abs() < 1e-12, "flux {flux}");
    }

    /// A moving wall drags the fluid along itself and cannot push fluid
    /// through itself: the normal component of the prescribed value goes.
    #[test]
    fn moving_wall_velocity_drops_the_normal_component() {
        let mut sp = spec("movingWallVelocity");
        sp.value_v = vec![Vec3::new(3.0, 1.0, 0.0)];
        let raw = vector_field("inlet", sp);

        let b = vector_boundary(&raw, &mesh_with_areas(), &[Vec3::ZERO, Vec3::ZERO])
            .expect("builds");

        // n = (-1,0,0): the x component is normal and must vanish.
        assert!(b.ref_value[0].x.abs() < 1e-12, "{:?}", b.ref_value[0]);
        assert!((b.ref_value[0].y - 1.0).abs() < 1e-12);
    }

    /// `p = p0 - |U|^2/2` where the flow comes in, `p0` where it leaves.
    #[test]
    fn total_pressure_is_bernoulli_on_inflow_and_p0_on_outflow() {
        let mut sp = spec("totalPressure");
        sp.extra.insert("p0".into(), "uniform 10".into());
        let mut raw = scalar_field("inlet", sp.clone());
        raw.boundary.insert("front".into(), sp);

        // Face 0 flows IN (phi < 0), face 1 flows out.
        let u_b = [Vec3::new(2.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0)];
        let phi_b = [-4.0 as Scalar, 4.0];

        let mut m = mesh_with_areas();
        // `front` is `empty` in the shared mesh, and topology beats the field
        // file; make it an ordinary patch so the outflow branch is reached.
        m.patches[1].kind = PatchKind::Generic;

        let b = scalar_boundary_with(
            &raw,
            &m,
            &[0.0, 0.0],
            BcInputs {
                u_b: Some(&u_b),
                phi_b: Some(&phi_b),
                ..Default::default()
            },
        )
        .expect("builds");

        assert!((b.ref_value[0] - (10.0 - 2.0)).abs() < 1e-12, "{}", b.ref_value[0]);
        assert!((b.ref_value[1] - 10.0).abs() < 1e-12, "{}", b.ref_value[1]);
    }

    /// SPEC-LIT §32.2: `fr = 0` from the start (a genuine Neumann condition,
    /// not a degenerate Dirichlet placeholder), with `q` held in `ref_value`
    /// exactly as `thermalWallFunction` holds its `T_w` there.
    #[test]
    fn fixed_flux_temperature_seeds_fr_zero_and_holds_q_in_ref_value() {
        let mut sp = spec("fixedFluxTemperature");
        sp.extra.insert("q".into(), "500".into());
        let raw = scalar_field("inlet", sp);

        let b = scalar_boundary(&raw, &mesh_with_areas(), &[300.0, 300.0]).expect("builds");

        assert_eq!(b.fr[0], 0.0);
        assert!((b.ref_value[0] - 500.0).abs() < 1e-12, "{}", b.ref_value[0]);
    }

    /// `fixedFluxTemperature` with no `q` entry is a case error naming the
    /// condition, not a silent zero flux.
    #[test]
    fn fixed_flux_temperature_without_q_is_an_error() {
        let sp = spec("fixedFluxTemperature");
        let raw = scalar_field("inlet", sp);

        let e = scalar_boundary(&raw, &mesh_with_areas(), &[300.0, 300.0])
            .expect_err("must refuse a missing q");
        let msg = e.to_string();
        assert!(msg.contains('q'), "{msg}");
    }

    /// A condition defined in terms of another field must say so rather than
    /// invent a value when that field is not there.
    #[test]
    fn a_derived_condition_without_its_input_is_an_error() {
        let mut sp = spec("turbulentIntensityKineticEnergyInlet");
        sp.extra.insert("turbulentIntensity".into(), "0.05".into());
        let raw = scalar_field("inlet", sp);

        let e = scalar_boundary(&raw, &mesh_with_areas(), &[0.0, 0.0])
            .expect_err("no U was supplied");
        assert!(e.to_string().contains("U"), "{e}");
    }

    // ------------------------------------------------------------------
    //  Pattern keys
    // ------------------------------------------------------------------

    /// A `".*"` boundaryField must give exactly what writing every patch out
    /// by hand gives. Before this, it matched nothing and every patch fell
    /// through to the default arm.
    #[test]
    fn a_regex_boundary_field_equals_the_explicit_one() {
        let m = mesh_with_areas();

        let mut explicit = RawScalarField {
            name: "psi".into(),
            ..Default::default()
        };
        let mut sp = spec("fixedValue");
        sp.value = vec![7.5];
        explicit.boundary.insert("inlet".into(), sp.clone());
        explicit.boundary.insert("front".into(), sp.clone());

        let mut pattern = RawScalarField {
            name: "psi".into(),
            ..Default::default()
        };
        pattern.boundary.insert("\".*\"".into(), sp);
        pattern.boundary_patterns.push("\".*\"".into());

        let a = scalar_boundary(&explicit, &m, &[1.0, 2.0]).expect("explicit");
        let b = scalar_boundary(&pattern, &m, &[1.0, 2.0]).expect("pattern");

        assert_eq!(a.fr, b.fr);
        assert_eq!(a.ref_value, b.ref_value);
        assert_eq!(a.ref_grad, b.ref_grad);
        assert_eq!(a.kind, b.kind);
        assert_eq!(a.value, b.value);
    }

    /// Exact wins over a pattern, whatever order they are written in.
    #[test]
    fn an_exact_patch_key_beats_a_pattern_that_also_matches() {
        let m = mesh_with_areas();

        let mut raw = RawScalarField {
            name: "psi".into(),
            ..Default::default()
        };
        let mut wild = spec("fixedValue");
        wild.value = vec![1.0];
        raw.boundary.insert("\".*\"".into(), wild);
        raw.boundary_patterns.push("\".*\"".into());

        let mut exact = spec("fixedValue");
        exact.value = vec![99.0];
        raw.boundary.insert("inlet".into(), exact);

        let b = scalar_boundary(&raw, &m, &[0.0, 0.0]).expect("builds");
        assert_eq!(b.ref_value[0], 99.0, "the exact `inlet` entry must win");
    }

    // ------------------------------------------------------------------
    //  SPEC-LIT 15.2 and 15.5 - the wall
    // ------------------------------------------------------------------

    /// `nutLowRe` means nu_t = 0 at the wall. `nutk` means it is not.
    #[test]
    fn nut_low_re_is_zero_at_the_wall_and_nutk_is_not() {
        let m = mesh_with_areas();

        let mut low = spec("nutLowReWallFunction");
        low.value = vec![0.004];
        let raw_low = scalar_field("inlet", low);
        let b = scalar_boundary(&raw_low, &m, &[0.003, 0.0]).expect("builds");
        assert_eq!(b.fr[0], 1.0);
        assert_eq!(b.ref_value[0], 0.0, "nutLowRe must pin nu_t to zero");
        assert_eq!(b.value[0], 0.0);

        let mut nutk = spec("nutkWallFunction");
        nutk.value = vec![0.004];
        let raw_nutk = scalar_field("inlet", nutk);
        let b = scalar_boundary(&raw_nutk, &m, &[0.003, 0.0]).expect("builds");
        assert_ne!(b.ref_value[0], 0.0, "nutk must not be pinned to zero");

        // And the face sets follow the same rule: nutLowRe is NOT a wall
        // function face, so no wall value is ever written onto it.
        assert!(nut_wall_faces(&raw_low, &m).expect("flags")[0] == false);
        assert!(nut_wall_faces(&raw_nutk, &m).expect("flags")[0]);
    }

    /// SPEC-LIT 15.5: each field decides for itself. The resolved-sublayer
    /// setup - `nut` low-Re, `epsilon` with a wall function - must give a
    /// constrained epsilon cell and NO wall value for nu_t.
    #[test]
    fn each_field_owns_its_own_wall_decision() {
        let m = mesh_with_areas();

        let raw_nut = scalar_field("inlet", spec("nutLowReWallFunction"));
        let raw_eps = scalar_field("inlet", spec("epsilonWallFunction"));

        let faces = WallFaces::from_case(&raw_eps, Some(&raw_nut), &m).expect("flags");
        assert!(faces.constrained_cells[0], "epsilon asked for a wall cell");
        assert!(!faces.nut[0], "nut refused a wall function and must be obeyed");

        // The opposite case, and the opposite failure.
        let raw_nut = scalar_field("inlet", spec("nutkWallFunction"));
        let raw_eps = scalar_field("inlet", spec("fixedValue"));
        let faces = WallFaces::from_case(&raw_eps, Some(&raw_nut), &m).expect("flags");
        assert!(!faces.constrained_cells[0]);
        assert!(faces.nut[0], "nutk must not be left inert by epsilon");
    }

    /// T20-TRB-04c T4 (SPEC-LIT §162.7, R-W1): `WallFaces::from_case` - the
    /// RAS route - refuses an LES wall model on `nut`, after the topology
    /// rule; a `nut` without one gives the flags it gave before.
    #[test]
    fn werner_wengle_under_a_ras_model_is_refused() {
        let m = mesh_with_wall();
        let eps = scalar_field("wall1", spec("epsilonWallFunction"));
        let mut nut = scalar_field("wall1", spec("wernerWengleWallFunction"));
        nut.name = "nut".into();
        let e = WallFaces::from_case(&eps, Some(&nut), &m).expect_err("R-W1").to_string();
        println!("T4 R-W1: {e}");
        assert_eq!(
            e,
            "nut: patch \"wall1\" gives nut wernerWengleWallFunction, an LES wall model (SPEC-LIT \
             30.1), but this case runs a RAS model, whose wall treatment is SPEC-LIT 29.1's; give \
             nut a RAS wall function (nutkWallFunction, nutUWallFunction) or nutLowReWallFunction, \
             or run the case as simulationType LES"
        );

        // Topology first: the name on cyclic (xMin, xMax) and empty (zMin,
        // zMax) patches only, the walls on nutLowReWallFunction.
        let m = cyclic_wall_empty_block();
        let mut nut = RawScalarField { name: "nut".into(), ..Default::default() };
        for p in ["xMin", "xMax", "zMin", "zMax"] {
            nut.boundary.insert(p.into(), spec("wernerWengleWallFunction"));
        }
        for p in ["yMin", "yMax"] {
            nut.boundary.insert(p.into(), spec("nutLowReWallFunction"));
        }
        let mut eps = RawScalarField { name: "epsilon".into(), ..Default::default() };
        for p in ["xMin", "xMax", "yMin", "yMax", "zMin", "zMax"] {
            eps.boundary.insert(p.into(), spec("epsilonWallFunction"));
        }
        let faces = WallFaces::from_case(&eps, Some(&nut), &m).expect("topology patches are skipped");
        assert!(faces.nut.iter().all(|f| !f));

        // A nut without it: each_field_owns_its_own_wall_decision's flags.
        let m = mesh_with_areas();
        let raw_nut = scalar_field("inlet", spec("nutLowReWallFunction"));
        let raw_eps = scalar_field("inlet", spec("epsilonWallFunction"));
        let faces = WallFaces::from_case(&raw_eps, Some(&raw_nut), &m).expect("flags");
        assert!(faces.constrained_cells[0] && !faces.nut[0]);
        let raw_nut = scalar_field("inlet", spec("nutkWallFunction"));
        let raw_eps = scalar_field("inlet", spec("fixedValue"));
        let faces = WallFaces::from_case(&raw_eps, Some(&raw_nut), &m).expect("flags");
        assert!(!faces.constrained_cells[0] && faces.nut[0]);
    }

    /// A 4x3x2 block, cyclic in x, walls in y, empty in z: xMin/xMax 6 faces
    /// each, yMin/yMax 8, zMin/zMax 12. The fixture of the two §15.5
    /// topology-rule tests below; its kinds and sizes are asserted first.
    fn cyclic_wall_empty_block() -> HostMesh {
        use crate::blockgen::{build_mesh, BlockSpec, GradedAxis};
        let ax = |n| GradedAxis { lo: 0.0, hi: 1.0, n, ..GradedAxis::default() };
        let mut b = BlockSpec { x: ax(4), y: ax(3), z: ax(2), ..BlockSpec::default() };
        b.set_cyclic_axis(0).expect("cyclic x");
        let m = build_mesh(&b).expect("mesh");
        let want = [
            ("xMin", PatchKind::Cyclic, 6),
            ("xMax", PatchKind::Cyclic, 6),
            ("yMin", PatchKind::Wall, 8),
            ("yMax", PatchKind::Wall, 8),
            ("zMin", PatchKind::Empty, 12),
            ("zMax", PatchKind::Empty, 12),
        ];
        assert_eq!(m.patches.len(), 6);
        for (p, (name, kind, size)) in m.patches.iter().zip(want) {
            assert_eq!((p.name.as_str(), p.kind, p.size), (name, kind, size));
        }
        assert_eq!(m.n_boundary_faces, 52);
        m
    }

    /// `type_name` on xMin, xMax, yMin and yMax; `rest` on zMin and zMax.
    fn named_on_four(field: &str, s: &PatchFieldSpec, rest: &PatchFieldSpec) -> RawScalarField {
        let mut raw = RawScalarField { name: field.into(), ..Default::default() };
        for p in ["xMin", "xMax", "yMin", "yMax"] {
            raw.boundary.insert(p.into(), s.clone());
        }
        for p in ["zMin", "zMax"] {
            raw.boundary.insert(p.into(), rest.clone());
        }
        raw
    }

    /// The number of flagged faces, asserted 16 first (so a failure prints the
    /// count) and then asserted to lie in yMin/yMax.
    fn wall_only(flags: &[bool], m: &HostMesh, what: &str) -> usize {
        let n = flags.iter().filter(|f| **f).count();
        assert_eq!(n, 16, "{what} flags {n} faces, want 16 (yMin + yMax)");
        let y = m.patches[2].start..m.patches[3].start + m.patches[3].size;
        for (bf, f) in flags.iter().enumerate() {
            assert!(!*f || y.contains(&bf), "{what}: face {bf} is flagged outside yMin/yMax");
        }
        n
    }

    /// SPEC-LIT §15.5 and §32.5.3.1 (T20-TRB-01): the topology decides first.
    /// A wall-function name on a cyclic or empty patch - the JSONC catch-all
    /// `"kind": "wall"` rule's doing - flags no face.
    #[test]
    fn a_topology_patch_never_gets_a_wall_flag_whatever_its_field_says() {
        let m = cyclic_wall_empty_block();
        let empty = spec("empty");
        let eps = named_on_four("epsilon", &spec("epsilonWallFunction"), &empty);
        let nut = named_on_four("nut", &spec("nutkWallFunction"), &empty);

        let n = wall_only(&wall_cell_faces(&eps, &m).expect("eps"), &m, "wall_cell_faces");
        assert_eq!(n, 16, "wall_cell_faces flags {n} faces, want 16 (yMin + yMax)");
        let n = wall_only(&nut_wall_faces(&nut, &m).expect("nut"), &m, "nut_wall_faces");
        assert_eq!(n, 16, "nut_wall_faces flags {n} faces, want 16");

        let wf = WallFaces::from_case(&eps, Some(&nut), &m).expect("wall faces");
        assert_eq!(wall_only(&wf.constrained_cells, &m, "constrained_cells"), 16);
        assert_eq!(wall_only(&wf.nut, &m, "WallFaces::nut"), 16);

        // The same name on the empties too: still only the two walls.
        let all = named_on_four("epsilon", &spec("epsilonWallFunction"), &spec("epsilonWallFunction"));
        let n = wall_only(&wall_cell_faces(&all, &m).expect("eps"), &m, "every patch");
        assert_eq!(n, 16, "with the name on every patch {n} faces are flagged, want 16");
    }

    /// The thermal half of the same rule: a heat-flux condition written on a
    /// cyclic patch contributes no thermal face.
    #[test]
    fn a_thermal_wall_on_a_topology_patch_contributes_no_face() {
        let m = cyclic_wall_empty_block();
        let mut q = spec("externalWallHeatFluxTemperature");
        q.extra.insert("mode".into(), "flux".into());
        q.extra.insert("q".into(), "100".into());
        let t = named_on_four("T", &q, &spec("empty"));

        let walls = thermal_walls(&t, &m).expect("thermal walls");
        let mut flags = vec![false; m.n_boundary_faces];
        for f in &walls.faces {
            flags[f.bf] = true;
        }
        assert_eq!(walls.faces.len(), 16, "{} thermal faces, want 16", walls.faces.len());
        assert_eq!(wall_only(&flags, &m, "thermal_walls"), 16);
    }

    // ------------------------------------------------------------------
    //  Rough walls - SPEC-LIT §15.3, completed by §29.2
    // ------------------------------------------------------------------

    /// "A rough type WITHOUT `Ks` is the §13.4 error it is today, now naming
    /// the missing key" - the error must name `Ks`.
    #[test]
    fn nutk_rough_wall_function_without_ks_is_an_error_naming_it() {
        let m = mesh();
        let raw = scalar_field("inlet", spec("nutkRoughWallFunction"));
        let err = NutRoughness::from_case(Some(&raw), &m).expect_err("Ks is missing");
        let msg = format!("{err}");
        assert!(msg.contains("Ks"), "error does not name the missing `Ks` entry: {msg}");
    }

    /// SPEC-LIT §15.5 (T20-THM-01): the topology decides first, so a rough
    /// name on the `empty` patch `front` needs no `Ks` (nor `z0`, nor a
    /// valid `n`): the face keeps [`NutRoughness::none`]'s values.
    #[test]
    fn a_rough_nut_name_on_an_empty_patch_needs_no_ks() {
        let m = mesh();
        let mut blended = spec("nutUBlendedWallFunction");
        blended.extra.insert("n".into(), "0".into());
        for s in [spec("nutkRoughWallFunction"), spec("nutkAtmRoughWallFunction"), blended] {
            let name = s.type_name.clone();
            let mut raw = scalar_field("front", s);
            raw.boundary.insert("inlet".into(), spec("zeroGradient"));
            let r = NutRoughness::from_case(Some(&raw), &m)
                .unwrap_or_else(|e| panic!("{name} on an empty patch must build: {e}"));
            assert_eq!(r.ks[1], 0.0, "{name}: ks");
            assert_eq!(r.cs[1], 0.5, "{name}: cs");
            assert!(!r.u_based[1], "{name}: u_based");
            assert_eq!(r.family[1], NutFamily::Standard, "{name}: family");
            assert_eq!(r.par[1], 0.0, "{name}: par");
        }
    }

    /// `Ks` is read, and `Cs` defaults to `0.5` (SPEC-LIT §15.3's "uniform
    /// sand" default) when the patch does not give one.
    #[test]
    fn nutk_rough_wall_function_reads_ks_and_defaults_cs() {
        let m = mesh();
        let mut s = spec("nutkRoughWallFunction");
        s.extra.insert("Ks".into(), "0.001".into());
        let raw = scalar_field("inlet", s);

        let r = NutRoughness::from_case(Some(&raw), &m).expect("builds");
        assert_eq!(r.ks[0], 0.001);
        assert_eq!(r.cs[0], 0.5);
        assert!(!r.u_based[0], "nutk is the k-based family");
    }

    /// An explicit `Cs` overrides the default.
    #[test]
    fn nutk_rough_wall_function_reads_an_explicit_cs() {
        let m = mesh();
        let mut s = spec("nutkRoughWallFunction");
        s.extra.insert("Ks".into(), "0.002".into());
        s.extra.insert("Cs".into(), "0.8".into());
        let raw = scalar_field("inlet", s);

        let r = NutRoughness::from_case(Some(&raw), &m).expect("builds");
        assert_eq!(r.ks[0], 0.002);
        assert_eq!(r.cs[0], 0.8);
    }

    /// `nutURoughWallFunction` is the velocity-based family - SPEC-LIT §15.1
    /// completed by §29.2 - and `NutRoughness` must say so per face.
    #[test]
    fn nutu_rough_wall_function_is_marked_velocity_based() {
        let m = mesh();
        let mut s = spec("nutURoughWallFunction");
        s.extra.insert("Ks".into(), "0.001".into());
        let raw = scalar_field("inlet", s);

        let r = NutRoughness::from_case(Some(&raw), &m).expect("builds");
        assert!(r.u_based[0]);
        assert_eq!(r.ks[0], 0.001);
    }

    /// The smooth `nutk`/`nutU` wall functions carry `Ks = 0` - what makes
    /// [`crate::wallfunctions::WallData`] collapse the rough kernels to the
    /// smooth ones without a separate code path.
    #[test]
    fn smooth_nut_wall_functions_carry_zero_roughness() {
        let m = mesh();
        for name in ["nutkWallFunction", "nutUWallFunction"] {
            let raw = scalar_field("inlet", spec(name));
            let r = NutRoughness::from_case(Some(&raw), &m).expect("builds");
            assert_eq!(r.ks[0], 0.0, "{name} must carry Ks = 0");
        }
    }

    /// No `nut` file at all: every face is smooth, same as
    /// [`NutRoughness::none`].
    #[test]
    fn no_nut_file_means_no_roughness_anywhere() {
        let m = mesh();
        let r = NutRoughness::from_case(None, &m).expect("builds");
        assert_eq!(r.ks, vec![0.0; m.n_boundary_faces]);
        assert_eq!(r.cs, vec![0.5; m.n_boundary_faces]);
        assert_eq!(r.u_based, vec![false; m.n_boundary_faces]);
    }

    /// SPEC-LIT §120.9: `nutkAtmRoughWallFunction` is the `k`-based family
    /// in the roughness length `z0`, read per face (a bare number, `uniform`
    /// or a list), and refused by name without one or with `z0 <= 0`.
    #[test]
    fn nutk_atm_rough_wall_function_reads_z0_and_refuses_without_it() {
        let m = mesh();
        let mut s = spec("nutkAtmRoughWallFunction");
        s.extra.insert("z0".into(), "uniform 0.03".into());
        let r = NutRoughness::from_case(Some(&scalar_field("inlet", s)), &m).expect("builds");
        assert_eq!(r.family[0], NutFamily::AtmRough);
        assert_eq!(r.par[0], 0.03);
        assert_eq!(r.ks[0], 0.0, "z0 is not a sand-grain height");
        assert!(!r.u_based[0], "the atmospheric ground is k-based");

        let mut s = spec("nutkAtmRoughWallFunction");
        s.extra.insert("z0".into(), "0.1".into());
        let r = NutRoughness::from_case(Some(&scalar_field("inlet", s)), &m).expect("builds");
        assert_eq!(r.par[0], 0.1);

        let raw = scalar_field("inlet", spec("nutkAtmRoughWallFunction"));
        let msg = format!("{}", NutRoughness::from_case(Some(&raw), &m).expect_err("no z0"));
        assert!(msg.contains("z0") && msg.contains("120.9"), "{msg}");

        let mut s = spec("nutkAtmRoughWallFunction");
        s.extra.insert("z0".into(), "uniform 0".into());
        let raw = scalar_field("inlet", s);
        let msg = format!("{}", NutRoughness::from_case(Some(&raw), &m).expect_err("z0 = 0"));
        assert!(msg.contains("positive"), "{msg}");
    }

    /// SPEC-LIT §120.9: `nutUBlendedWallFunction` is velocity-based, with
    /// the blend exponent `n` defaulting to 4 and refused when not positive.
    #[test]
    fn nutu_blended_wall_function_reads_n_and_is_velocity_based() {
        let m = mesh();
        let r = NutRoughness::from_case(
            Some(&scalar_field("inlet", spec("nutUBlendedWallFunction"))),
            &m,
        )
        .expect("builds");
        assert_eq!(r.family[0], NutFamily::Blended);
        assert_eq!(r.par[0], 4.0);
        assert!(r.u_based[0]);

        let mut s = spec("nutUBlendedWallFunction");
        s.extra.insert("n".into(), "2".into());
        let r = NutRoughness::from_case(Some(&scalar_field("inlet", s)), &m).expect("builds");
        assert_eq!(r.par[0], 2.0);

        let mut s = spec("nutUBlendedWallFunction");
        s.extra.insert("n".into(), "-1".into());
        let raw = scalar_field("inlet", s);
        let msg = format!("{}", NutRoughness::from_case(Some(&raw), &m).expect_err("n < 0"));
        assert!(msg.contains("exponent"), "{msg}");
    }

    // ------------------------------------------------------------------
    //  SPEC-LIT §29.1: wallTreatment preset expansion (route a)
    // ------------------------------------------------------------------

    /// One `inlet` patch (Generic) and one `wall1` patch (Wall) - what the
    /// preset-expansion tests need that [`mesh`] does not have.
    fn mesh_with_wall() -> HostMesh {
        HostMesh {
            n_cells: 2,
            n_internal_faces: 1,
            n_boundary_faces: 2,
            owner: vec![0],
            neighbour: vec![1],
            b_face_cells: vec![0, 1],
            patches: vec![
                PatchInfo {
                    name: "inlet".into(),
                    type_name: "patch".into(),
                    kind: PatchKind::Generic,
                    start: 0,
                    size: 1,
                    nbr_patch: None,
                },
                PatchInfo {
                    name: "wall1".into(),
                    type_name: "wall".into(),
                    kind: PatchKind::Wall,
                    start: 1,
                    size: 1,
                    nbr_patch: None,
                },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn preset_fills_in_a_wall_patch_the_field_left_out() {
        let m = mesh_with_wall();
        let mut raw = RawScalarField {
            name: "nut".into(),
            ..Default::default()
        };
        apply_wall_treatment_defaults(
            &mut raw,
            "nut",
            &m,
            crate::io::case::WallTreatment::Standard,
            None,
        )
        .expect("applies");
        assert_eq!(raw.spec("wall1").unwrap().unwrap().type_name, "nutkWallFunction");
        // A non-wall patch never gets a default from this preset.
        assert!(raw.spec("inlet").unwrap().is_none());
    }

    /// Route (a)'s precedence: an explicit per-field entry already on the
    /// patch is never overwritten by the preset default.
    #[test]
    fn preset_never_overrides_an_explicit_patch_entry() {
        let m = mesh_with_wall();
        let mut raw = scalar_field("wall1", spec("nutUWallFunction"));
        raw.name = "nut".into();
        apply_wall_treatment_defaults(
            &mut raw,
            "nut",
            &m,
            crate::io::case::WallTreatment::Standard,
            None,
        )
        .expect("applies");
        assert_eq!(raw.spec("wall1").unwrap().unwrap().type_name, "nutUWallFunction");
    }

    #[test]
    fn each_field_gets_its_own_row_entry() {
        let m = mesh_with_wall();
        for (field, treatment, want) in [
            ("nut", crate::io::case::WallTreatment::Spalding, "nutUWallFunction"),
            ("k", crate::io::case::WallTreatment::LowRe, "kLowReWallFunction"),
            ("epsilon", crate::io::case::WallTreatment::LowRe, "fixedValue"),
            ("omega", crate::io::case::WallTreatment::Standard, "omegaWallFunction"),
        ] {
            let mut raw = RawScalarField {
                name: field.into(),
                ..Default::default()
            };
            apply_wall_treatment_defaults(&mut raw, field, &m, treatment, None).expect("applies");
            assert_eq!(raw.spec("wall1").unwrap().unwrap().type_name, want, "{field}/{treatment:?}");
        }
    }

    #[test]
    fn rough_preset_writes_ks_and_cs_onto_the_synthesised_entry() {
        let m = mesh_with_wall();
        let mut raw = RawScalarField {
            name: "nut".into(),
            ..Default::default()
        };
        let rough = crate::io::case::Roughness { ks: 0.002, cs: 0.7 };
        apply_wall_treatment_defaults(
            &mut raw,
            "nut",
            &m,
            crate::io::case::WallTreatment::Rough,
            Some(rough),
        )
        .expect("applies");
        let s = raw.spec("wall1").unwrap().unwrap();
        assert_eq!(s.type_name, "nutkRoughWallFunction");
        assert_eq!(s.extra.get("Ks").unwrap(), "0.002");
        assert_eq!(s.extra.get("Cs").unwrap(), "0.7");
    }

    /// §29.3: `lowRe` pins the molecular resistance already there - `T`
    /// gets no default from this preset at all.
    #[test]
    fn low_re_writes_no_thermal_default() {
        let m = mesh_with_wall();
        let mut raw = RawScalarField {
            name: "T".into(),
            ..Default::default()
        };
        apply_wall_treatment_defaults(
            &mut raw,
            "T",
            &m,
            crate::io::case::WallTreatment::LowRe,
            None,
        )
        .expect("applies");
        assert!(raw.spec("wall1").unwrap().is_none());
    }

    // ------------------------------------------------------------------
    //  SPEC-LIT §30.1: the LES preset mapping
    // ------------------------------------------------------------------

    #[test]
    fn les_preset_maps_standard_and_spalding_to_werner_wengle() {
        use crate::io::case::WallTreatment;
        let m = mesh_with_wall();
        for wt in [WallTreatment::Standard, WallTreatment::Spalding] {
            let mut raw = RawScalarField { name: "nut".into(), ..Default::default() };
            apply_les_wall_treatment_defaults(&mut raw, "nut", &m, wt).expect("applies");
            assert_eq!(
                raw.spec("wall1").unwrap().unwrap().type_name,
                "wernerWengleWallFunction",
                "{wt:?}"
            );
        }
    }

    #[test]
    fn les_preset_maps_low_re_to_resolved() {
        use crate::io::case::WallTreatment;
        let m = mesh_with_wall();
        let mut raw = RawScalarField { name: "nut".into(), ..Default::default() };
        apply_les_wall_treatment_defaults(&mut raw, "nut", &m, WallTreatment::LowRe)
            .expect("applies");
        assert_eq!(raw.spec("wall1").unwrap().unwrap().type_name, "nutLowReWallFunction");
    }

    #[test]
    fn les_preset_refuses_rough_and_names_the_two() {
        use crate::io::case::WallTreatment;
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        crate::io::contract::reset_warnings();

        let m = mesh_with_wall();
        let mut raw = RawScalarField { name: "nut".into(), ..Default::default() };
        let err = apply_les_wall_treatment_defaults(&mut raw, "nut", &m, WallTreatment::Rough)
            .expect_err("no LES wall model for rough yet");
        let msg = err.to_string();
        assert!(msg.contains("wernerWengle"), "{msg}");
    }

    /// A field this preset has no opinion about (only `nut` matters under
    /// LES) is a no-op, the same convention the RAS preset uses for a field
    /// outside its own table.
    #[test]
    fn les_preset_is_a_no_op_for_every_field_but_nut() {
        use crate::io::case::WallTreatment;
        let m = mesh_with_wall();
        for field in ["k", "epsilon", "omega", "T", "U"] {
            let mut raw = RawScalarField { name: field.into(), ..Default::default() };
            apply_les_wall_treatment_defaults(&mut raw, field, &m, WallTreatment::Standard)
                .expect("applies");
            assert!(raw.spec("wall1").unwrap().is_none(), "{field}");
        }
    }

    /// SPEC-LIT §30.2's own requirement: `validate_wall_rows` must not choke
    /// on a Werner-Wengle `nut` row - an LES case never carries `k`/
    /// `epsilon`/`omega`, so there is nothing for it to disagree with, and
    /// the row is accepted exactly as a lone `nutkWallFunction` would be.
    #[test]
    fn validate_wall_rows_accepts_the_werner_wengle_row() {
        let m = mesh_with_wall();
        let mut raw_nut = scalar_field("wall1", spec("wernerWengleWallFunction"));
        raw_nut.name = "nut".into();

        validate_wall_rows(&m.patches, Some(&mut raw_nut), None, None, None)
            .expect("a lone WW row has nothing to conflict with");
        // And the type was left exactly as the case wrote it - no
        // `-permissive` correction was needed.
        assert_eq!(raw_nut.spec("wall1").unwrap().unwrap().type_name, "wernerWengleWallFunction");
    }

    #[test]
    fn every_other_preset_defaults_t_to_the_thermal_wall_function() {
        let m = mesh_with_wall();
        for wt in [
            crate::io::case::WallTreatment::Standard,
            crate::io::case::WallTreatment::Spalding,
            crate::io::case::WallTreatment::Rough,
        ] {
            let mut raw = RawScalarField {
                name: "T".into(),
                ..Default::default()
            };
            apply_wall_treatment_defaults(&mut raw, "T", &m, wt, None).expect("applies");
            assert_eq!(raw.spec("wall1").unwrap().unwrap().type_name, "thermalWallFunction");
        }
    }

    // ------------------------------------------------------------------
    //  SPEC-LIT §29.1 point 3: the wall-row consistency contract
    // ------------------------------------------------------------------

    /// The running example from SPEC-LIT §29.1 itself: `nutLowReWallFunction`
    /// together with `epsilonWallFunction` is a contradiction, and strict
    /// mode refuses it naming both types and the two ways to fix it.
    #[test]
    fn nut_low_re_with_epsilon_wall_function_is_the_named_contradiction() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);

        let row = WallRow {
            nut: Some(BcKind::NutLowReWallFunction),
            k: None,
            epsilon: Some(BcKind::EpsilonWallFunction),
            omega: None,
        };
        let err = validate_wall_row("wall1", row).expect_err("must be refused");
        let msg = err.to_string();
        assert!(msg.contains("wall1"), "{msg}");
        assert!(msg.contains("nutLowReWallFunction"), "{msg}");
        assert!(msg.contains("epsilonWallFunction"), "{msg}");
        assert!(msg.contains("fixedValue"), "{msg} (epsilon's lowRe completion)");
        assert!(msg.contains("nutkWallFunction"), "{msg} (nut's full completion)");
    }

    /// `-permissive` substitutes the row implied by `nut` and says so.
    #[test]
    fn permissive_substitutes_the_row_implied_by_nut() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::reset_warnings();
        crate::io::contract::set_permissive(true);

        let row = WallRow {
            nut: Some(BcKind::NutLowReWallFunction),
            k: None,
            epsilon: Some(BcKind::EpsilonWallFunction),
            omega: None,
        };
        let corrected = validate_wall_row("wall1", row).expect("permissive resolves it");
        assert_eq!(corrected.nut, Some(BcKind::NutLowReWallFunction));
        assert_eq!(corrected.epsilon, Some(BcKind::FixedValue));

        crate::io::contract::set_permissive(false);
    }

    /// Every preset row is internally consistent - the common case must never
    /// be flagged.
    #[test]
    fn every_preset_row_is_already_consistent() {
        for wt in [
            crate::io::case::WallTreatment::Standard,
            crate::io::case::WallTreatment::Spalding,
            crate::io::case::WallTreatment::Rough,
            crate::io::case::WallTreatment::LowRe,
        ] {
            let nut = BcKind::from_name(wt.nut_type(), "nut", "wall1").unwrap();
            let k = BcKind::from_name(wt.k_type(), "k", "wall1").unwrap();
            let epsilon = BcKind::from_name(wt.epsilon_type(), "epsilon", "wall1").unwrap();
            let omega = BcKind::from_name(wt.omega_type(), "omega", "wall1").unwrap();

            let row = WallRow {
                nut: Some(nut),
                k: Some(k),
                epsilon: Some(epsilon),
                omega: Some(omega),
            };
            let corrected = validate_wall_row("wall1", row).unwrap_or_else(|e| {
                panic!("{:?} row flagged as inconsistent: {e}", wt)
            });
            assert_eq!(corrected.nut, row.nut);
            assert_eq!(corrected.k, row.k);
            assert_eq!(corrected.epsilon, row.epsilon);
            assert_eq!(corrected.omega, row.omega);
        }
    }

    /// A field with no opinion (`fixedValue`) never conflicts with one that
    /// has one - SPEC-LIT §15.5's independence, preserved by this check.
    #[test]
    fn a_field_with_no_opinion_never_conflicts() {
        let row = WallRow {
            nut: Some(BcKind::NutkWallFunction),
            k: None,
            epsilon: Some(BcKind::FixedValue),
            omega: None,
        };
        let corrected = validate_wall_row("wall1", row).expect("no conflict");
        assert_eq!(corrected.epsilon, Some(BcKind::FixedValue));
    }

    #[test]
    fn fixed_value_is_fr_one() {
        let mut raw = RawScalarField {
            name: "T".into(),
            ..Default::default()
        };
        let mut s = spec("fixedValue");
        s.value = vec![900.0];
        raw.boundary.insert("inlet".into(), s);

        let b = scalar_boundary(&raw, &mesh(), &[300.0, 300.0]).unwrap();
        assert_eq!(b.fr[0], 1.0);
        assert_eq!(b.ref_value[0], 900.0);
        assert_eq!(b.ref_grad[0], 0.0);
        assert_eq!(b.value[0], 900.0);
    }

    #[test]
    fn zero_gradient_is_fr_zero() {
        let mut raw = RawScalarField {
            name: "T".into(),
            ..Default::default()
        };
        raw.boundary.insert("inlet".into(), spec("zeroGradient"));

        let b = scalar_boundary(&raw, &mesh(), &[300.0, 300.0]).unwrap();
        assert_eq!(b.fr[0], 0.0);
        assert_eq!(b.ref_grad[0], 0.0);
        // psi_b = psi_P when the gradient is zero.
        assert_eq!(b.value[0], 300.0);
    }

    #[test]
    fn fixed_gradient_keeps_the_gradient() {
        let mut raw = RawScalarField {
            name: "T".into(),
            ..Default::default()
        };
        let mut s = spec("fixedGradient");
        s.gradient = vec![5.0];
        raw.boundary.insert("inlet".into(), s);

        let b = scalar_boundary(&raw, &mesh(), &[300.0, 300.0]).unwrap();
        assert_eq!(b.fr[0], 0.0);
        assert_eq!(b.ref_grad[0], 5.0);
    }

    #[test]
    fn mixed_interpolates_between_the_two() {
        let mut raw = RawScalarField {
            name: "T".into(),
            ..Default::default()
        };
        let mut s = spec("mixed");
        s.ref_value = vec![900.0];
        s.ref_gradient = vec![0.0];
        s.value_fraction = vec![0.25];
        raw.boundary.insert("inlet".into(), s);

        let b = scalar_boundary(&raw, &mesh(), &[300.0, 300.0]).unwrap();
        assert_eq!(b.fr[0], 0.25);
        // 0.25*900 + 0.75*300
        assert!((b.value[0] - 450.0).abs() < 1e-12);
    }

    /// The one that matters: the mesh, not the field file, decides `empty`.
    #[test]
    fn topology_beats_the_field_file() {
        let mut raw = RawScalarField {
            name: "T".into(),
            ..Default::default()
        };
        let mut s = spec("fixedValue");
        s.value = vec![1234.0];
        // A fixedValue on a patch the mesh says is empty.
        raw.boundary.insert("front".into(), s);

        let b = scalar_boundary(&raw, &mesh(), &[300.0, 300.0]).unwrap();
        assert_eq!(b.kind[1], BcKind::Empty as Label);
        assert_eq!(b.fr[1], 0.0);
        assert_ne!(b.ref_value[1], 1234.0);
    }

    #[test]
    fn a_missing_patch_holds_its_cell_value() {
        let raw = RawScalarField {
            name: "T".into(),
            ..Default::default()
        };
        let b = scalar_boundary(&raw, &mesh(), &[321.0, 300.0]).unwrap();
        assert_eq!(b.kind[0], BcKind::Calculated as Label);
        assert_eq!(b.value[0], 321.0);
    }

    #[test]
    fn no_slip_is_zero_not_the_internal_value() {
        let mut raw = RawVectorField {
            name: "U".into(),
            ..Default::default()
        };
        raw.boundary.insert("inlet".into(), spec("noSlip"));

        let internal = vec![Vec3::new(2.0, 0.0, 0.0), Vec3::default()];
        let b = vector_boundary(&raw, &mesh(), &internal).unwrap();
        assert_eq!(b.fr[0], 1.0);
        assert_eq!(b.value[0], Vec3::default());
    }

    #[test]
    fn a_uniform_entry_spreads_over_the_patch() {
        let v = spread(&[7.0], 4, 0.0, "value", "p").unwrap();
        assert_eq!(v, vec![7.0; 4]);
    }

    #[test]
    fn a_wrong_length_list_is_an_error() {
        assert!(spread(&[1.0, 2.0], 4, 0.0, "value", "p").is_err());
    }
    /// The OpenFOAM-directory route runs the same §29.1 contract as the
    /// JSONC route. Regression for the gap where only JSONC validated.
    #[test]
    fn raw_field_route_refuses_a_mixed_wall_row() {
        let _guard = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);

        let patches = vec![crate::mesh::PatchInfo {
            name: "ceiling".into(),
            type_name: "wall".into(),
            kind: crate::mesh::PatchKind::Wall,
            start: 0,
            size: 1,
            nbr_patch: None,
        }];
        let mk = |ty: &str| {
            let mut f = RawScalarField::default();
            let mut spec = crate::io::fields::PatchFieldSpec::default();
            spec.type_name = ty.into();
            f.boundary.insert("ceiling".into(), spec);
            f
        };
        let mut nut = mk("nutLowReWallFunction");
        let mut k = mk("kqRWallFunction");
        let mut eps = mk("epsilonWallFunction");

        let err = validate_wall_rows(
            &patches,
            Some(&mut nut),
            Some(&mut k),
            Some(&mut eps),
            None,
        )
        .expect_err("the lowRe/full mix must be refused");
        let msg = format!("{err}");
        assert!(msg.contains("ceiling"), "{msg}");
        assert!(msg.contains("nutLowReWallFunction"), "{msg}");
    }

    // ------------------------------------------------------------------
    //  SPEC-LIT 120.1 - the Function1 boundary conditions
    // ------------------------------------------------------------------

    /// A 2x2x1 box with real geometry; patches xmin..zmax, xmin first with
    /// two faces whose centres sit at y = 1/8 and y = 3/8.
    fn box_host() -> HostMesh {
        let (mut m, points, faces) =
            crate::mesh::topology::tests::box_mesh([2, 2, 1], Vec3::new(0.5, 0.25, 1.0));
        m.compute_geometry(&points, &faces).expect("geometry");
        m
    }

    /// A raw scalar field of any name, one patch entry.
    fn named_scalar_field(name: &str, patch: &str, s: PatchFieldSpec) -> RawScalarField {
        let mut raw = RawScalarField {
            name: name.into(),
            ..Default::default()
        };
        raw.boundary.insert(patch.into(), s);
        raw
    }

    /// A raw vector field named U, one patch entry.
    fn named_vector_field(patch: &str, s: PatchFieldSpec) -> RawVectorField {
        let mut raw = RawVectorField {
            name: "U".into(),
            ..Default::default()
        };
        raw.boundary.insert(patch.into(), s);
        raw
    }

    /// `uniformFixedValue` / `uniformTotalPressure` / ... with one plain
    /// entry (SPEC-LIT 120.1's forms 1-3).
    fn f1_spec(type_name: &str, key: &str, text: &str) -> PatchFieldSpec {
        let mut sp = PatchFieldSpec {
            type_name: type_name.into(),
            ..Default::default()
        };
        sp.extra.insert(key.into(), text.into());
        sp
    }

    /// `uniformFixedValue` on xmin must be bitwise `fixedValue` with the same
    /// constant, on a scalar field and on a vector field (SPEC-LIT 120.1:
    /// the condition is exactly its static twin).
    #[test]
    fn uniform_fixed_value_with_a_constant_is_fixed_value_bitwise() {
        let m = box_host();
        let xmin = m.patches[0].name.clone();

        let uf = f1_spec("uniformFixedValue", "uniformValue", "2.5");
        let mut fv = PatchFieldSpec {
            type_name: "fixedValue".into(),
            ..Default::default()
        };
        fv.value = vec![2.5];
        let a = scalar_boundary(
            &named_scalar_field("T", &xmin, uf),
            &m,
            &vec![0.0; m.n_cells],
        )
        .unwrap();
        let b = scalar_boundary(
            &named_scalar_field("T", &xmin, fv),
            &m,
            &vec![0.0; m.n_cells],
        )
        .unwrap();
        for i in 0..m.patches[0].size {
            assert_eq!(a.kind[i], b.kind[i]);
            assert_eq!(a.fr[i].to_bits(), b.fr[i].to_bits());
            assert_eq!(a.ref_value[i].to_bits(), b.ref_value[i].to_bits());
            assert_eq!(a.ref_grad[i].to_bits(), b.ref_grad[i].to_bits());
            assert_eq!(a.value[i].to_bits(), b.value[i].to_bits());
        }

        let uf = f1_spec("uniformFixedValue", "uniformValue", "(1 2 3)");
        let mut fv = PatchFieldSpec {
            type_name: "fixedValue".into(),
            ..Default::default()
        };
        fv.value_v = vec![Vec3::new(1.0, 2.0, 3.0)];
        let a = vector_boundary(
            &named_vector_field(&xmin, uf),
            &m,
            &vec![Vec3::ZERO; m.n_cells],
        )
        .unwrap();
        let b = vector_boundary(
            &named_vector_field(&xmin, fv),
            &m,
            &vec![Vec3::ZERO; m.n_cells],
        )
        .unwrap();
        for i in 0..m.patches[0].size {
            assert_eq!(a.kind[i], b.kind[i]);
            assert_eq!(a.fr[i].to_bits(), b.fr[i].to_bits());
            assert_eq!(a.ref_value[i], b.ref_value[i]);
            assert_eq!(a.ref_grad[i], b.ref_grad[i]);
            assert_eq!(a.value[i], b.value[i]);
        }
    }

    /// A time-varying Function1 through the pre-existing entry point is
    /// refused, naming the setting, that it is time-varying, the section, and
    /// the timed entry to call instead (SPEC-LIT 120.1).
    #[test]
    fn a_time_varying_function1_is_refused_where_the_clock_does_not_advance() {
        let m = box_host();
        let xmin = m.patches[0].name.clone();
        let raw = named_scalar_field(
            "T",
            &xmin,
            f1_spec("uniformFixedValue", "uniformValue", "table ((0 0) (1 2))"),
        );

        let e = scalar_boundary(&raw, &m, &vec![0.0; m.n_cells])
            .expect_err("a time-varying Function1 must be refused here");
        let msg = e.to_string();
        assert!(
            msg.contains(&format!("T: boundaryField/{xmin}/uniformValue")),
            "{msg}"
        );
        assert!(msg.contains("time-varying"), "{msg}");
        assert!(msg.contains("SPEC-LIT 120.1"), "{msg}");
        assert!(msg.contains("setup_scalar_field_timed"), "{msg}");
    }

    /// The timed path seeds the triple at t_start - the entries are bitwise
    /// `host_values(t_start)`, what the device writes at t_start - and a
    /// table whose outOfBounds `error` fires over the run is refused there
    /// (SPEC-LIT 120.1).
    #[test]
    fn the_timed_path_seeds_t_start() {
        let m = box_host();
        let xmin = &m.patches[0].name.clone();
        let raw = named_scalar_field(
            "T",
            xmin,
            f1_spec("uniformFixedValue", "uniformValue", "table ((0 0) (1 2))"),
        );
        let internal = vec![0.0; m.n_cells];
        let f1 = F1Setup {
            t_start: 0.5,
            t_end: 1.0,
            case_dir: None,
        };

        let (b, timed) = scalar_boundary_timed(&raw, &m, &internal, BcInputs::default(), &f1)
            .expect("the timed path builds");
        assert_eq!(timed.len(), 1, "one time-varying patch");
        let tp = &timed[0];
        assert_eq!(tp.patch, *xmin);
        assert_eq!(tp.start, m.patches[0].start);
        assert_eq!(tp.n, m.patches[0].size);
        assert_eq!(tp.target, crate::function1::F1Target::RefValue);

        let want = tp.host_values(0.5);
        for i in 0..m.patches[0].size {
            assert_eq!((b.ref_value[m.patches[0].start + i] as f64).to_bits(), 1.0f64.to_bits());
            assert_eq!(
                b.ref_value[m.patches[0].start + i].to_bits(),
                want[i].to_bits(),
                "the triple at t_start is host_values(t_start), bitwise"
            );
        }

        // form 5 with `outOfBounds error`, and a run that leaves the table:
        // refused at setup (SPEC-LIT 120.1, out of bounds settled there).
        let mut sp = PatchFieldSpec {
            type_name: "uniformFixedValue".into(),
            ..Default::default()
        };
        sp.dicts.insert(
            "uniformValue".into(),
            "type table; values ((0 0) (1 2)); outOfBounds error;".into(),
        );
        let raw5 = named_scalar_field("T", xmin, sp);
        let f15 = F1Setup {
            t_start: 0.0,
            t_end: 5.0,
            case_dir: None,
        };
        let e = scalar_boundary_timed(&raw5, &m, &internal, BcInputs::default(), &f15)
            .expect_err("the run leaves the table");
        assert!(e.to_string().contains("outOfBounds error"), "{e}");
    }

    /// `uniformTotalPressure` with a constant `p0` is bitwise `totalPressure`
    /// with the same `p0` (SPEC-LIT 120.1: the value feeds the same arm).
    #[test]
    fn uniform_total_pressure_with_a_constant_is_total_pressure_bitwise() {
        let m = box_host();
        let xmin = m.patches[0].name.clone();
        // Any non-zero INFLOW velocity: xmin's outward normal is -x, so a
        // velocity along +x crosses INTO the domain (16 boundary faces on
        // the 2x2x1 box).
        let u_b = vec![Vec3::new(3.0, 0.0, 0.0); m.n_boundary_faces];
        let inputs = BcInputs {
            u_b: Some(&u_b),
            ..Default::default()
        };

        let a = scalar_boundary_with(
            &named_scalar_field("p", &xmin, f1_spec("uniformTotalPressure", "p0", "3")),
            &m,
            &vec![0.0; m.n_cells],
            inputs,
        )
        .unwrap();
        let b = scalar_boundary_with(
            &named_scalar_field("p", &xmin, f1_spec("totalPressure", "p0", "3")),
            &m,
            &vec![0.0; m.n_cells],
            inputs,
        )
        .unwrap();
        for i in 0..m.patches[0].size {
            assert_eq!(a.kind[i], b.kind[i]);
            assert_eq!(a.fr[i].to_bits(), b.fr[i].to_bits());
            assert_eq!(a.ref_value[i].to_bits(), b.ref_value[i].to_bits());
            assert_eq!(a.ref_grad[i].to_bits(), b.ref_grad[i].to_bits());
            assert_eq!(a.value[i].to_bits(), b.value[i].to_bits());
        }
    }

    /// `uniformInletOutlet` reads its `uniformInletValue`; a
    /// `uniformFixedGradient` with `uniformGradient` is the Function1 path
    /// and with only `gradient` is today's static path, unchanged (SPEC-LIT
    /// 120.1's table).
    #[test]
    fn uniform_inlet_outlet_and_uniform_gradient() {
        let m = box_host();
        let xmin = m.patches[0].name.clone();
        let internal = vec![0.0; m.n_cells];

        let b = scalar_boundary(
            &named_scalar_field(
                "psi",
                &xmin,
                f1_spec("uniformInletOutlet", "uniformInletValue", "4"),
            ),
            &m,
            &internal,
        )
        .unwrap();
        for i in 0..m.patches[0].size {
            assert_eq!(b.kind[i], BcKind::InletOutlet as Label);
            assert_eq!((b.fr[i] as f64).to_bits(), 1.0f64.to_bits());
            assert_eq!((b.ref_value[i] as f64).to_bits(), 4.0f64.to_bits());
        }

        let b = scalar_boundary(
            &named_scalar_field(
                "psi",
                &xmin,
                f1_spec("uniformFixedGradient", "uniformGradient", "0.5"),
            ),
            &m,
            &internal,
        )
        .unwrap();
        for i in 0..m.patches[0].size {
            assert_eq!(b.kind[i], BcKind::FixedGradient as Label);
            assert_eq!((b.ref_grad[i] as f64).to_bits(), 0.5f64.to_bits());
        }

        // No `uniformGradient` entry: the static `gradient` path, unchanged.
        let mut sp = PatchFieldSpec {
            type_name: "uniformFixedGradient".into(),
            ..Default::default()
        };
        sp.gradient = vec![0.25];
        let b = scalar_boundary(
            &named_scalar_field("psi", &xmin, sp),
            &m,
            &internal,
        )
        .unwrap();
        for i in 0..m.patches[0].size {
            assert_eq!(b.kind[i], BcKind::FixedGradient as Label);
            assert_eq!((b.ref_grad[i] as f64).to_bits(), 0.25f64.to_bits());
        }
    }

    /// `fixedProfile` is a Function1 of the face coordinate: with
    /// `direction (0 1 0)` every xmin face sits at the table value of its
    /// centre's y, bitwise; a zero direction is refused (SPEC-LIT 120.1).
    #[test]
    fn fixed_profile_is_a_function1_of_the_face_coordinate() {
        let m = box_host();
        let xmin = &m.patches[0].name.clone();
        let mut sp = f1_spec("fixedProfile", "profile", "table ((0 0) (8 8))");
        sp.extra.insert("direction".into(), "(0 1 0)".into());
        let raw = named_scalar_field("T", xmin, sp);
        let b = scalar_boundary(&raw, &m, &vec![0.0; m.n_cells]).unwrap();

        let bc = m.geom64();
        for i in 0..m.patches[0].size {
            let y = bc.b_cf[m.patches[0].start + i].y;
            let got = b.ref_value[m.patches[0].start + i];
            assert_eq!(
                got.to_bits(),
                (y as Scalar).to_bits(),
                "ref_value {} vs the face centre's y {y}",
                got
            );
        }

        let mut bad = f1_spec("fixedProfile", "profile", "table ((0 0) (8 8))");
        bad.extra.insert("direction".into(), "(0 0 0)".into());
        let e = scalar_boundary(
            &named_scalar_field("T", xmin, bad),
            &m,
            &vec![0.0; m.n_cells],
        )
        .expect_err("a zero direction is refused");
        assert!(e.to_string().contains("direction"), "{e}");
    }

    /// `flowRateInletVelocity`'s rate is a Function1 (SPEC-LIT 120.1): a
    /// constant is bitwise today's condition, a time-varying one is refused
    /// through the static entry point and becomes one TimedPatch - three
    /// components per face - through the timed one.
    #[test]
    fn a_flow_rate_function1() {
        let m = box_host();
        let xmin = &m.patches[0].name.clone();
        let internal = vec![Vec3::ZERO; m.n_cells];

        let a = vector_boundary(
            &named_vector_field(
                xmin,
                f1_spec("flowRateInletVelocity", "volumetricFlowRate", "constant 0.2"),
            ),
            &m,
            &internal,
        )
        .unwrap();
        let b = vector_boundary(
            &named_vector_field(
                xmin,
                f1_spec("flowRateInletVelocity", "volumetricFlowRate", "0.2"),
            ),
            &m,
            &internal,
        )
        .unwrap();
        for i in 0..m.patches[0].size {
            assert_eq!(a.kind[i], b.kind[i]);
            assert_eq!(a.fr[i].to_bits(), b.fr[i].to_bits());
            assert_eq!(a.ref_value[i], b.ref_value[i]);
            assert_eq!(a.ref_grad[i], b.ref_grad[i]);
            assert_eq!(a.value[i], b.value[i]);
        }

        // A linearRamp-scaled rate, form 5 (SPEC-LIT 120.1's five forms).
        let ramp_dict = "type scale; scale { type linearRamp; start 0.25; duration 0.5; } \
                         value constant 0.2;";
        let mut sp = PatchFieldSpec {
            type_name: "flowRateInletVelocity".into(),
            ..Default::default()
        };
        sp.dicts.insert("volumetricFlowRate".into(), ramp_dict.into());

        let e = vector_boundary(&named_vector_field(xmin, sp.clone()), &m, &internal)
            .expect_err("a time-varying rate is refused here");
        let msg = e.to_string();
        assert!(msg.contains("time-varying"), "{msg}");
        assert!(msg.contains("setup_vector_field_timed"), "{msg}");

        let (_, timed) = vector_boundary_timed(
            &named_vector_field(xmin, sp),
            &m,
            &internal,
            BcInputs::default(),
            &F1Setup {
                t_start: 0.0,
                t_end: 1.0,
                case_dir: None,
            },
        )
        .expect("the timed path builds");
        assert_eq!(timed.len(), 1);
        assert_eq!(timed[0].n_t, 3, "three components per face");
    }

    // ------------------------------------------------------------------
    //  SPEC-LIT 120.3 - the wall and slip family
    // ------------------------------------------------------------------

    /// A raw vector field with several patch entries at once.
    fn vf(patches: &[(&str, PatchFieldSpec)]) -> RawVectorField {
        let mut raw = RawVectorField {
            name: "U".into(),
            ..Default::default()
        };
        for (p, s) in patches {
            raw.boundary.insert((*p).into(), s.clone());
        }
        raw
    }

    /// The matrix triple of (120.3h) for each of the four tensorial names,
    /// EXACT: `fr = (tr F - n.F.n)/2` recomputed off the packed `dm` block
    /// and the face's f64 unit normal cast once, `ref_value = r` and
    /// `ref_grad = g` the case's own vectors verbatim, and the `value` seed
    /// the face value (120.3a) - bitwise the host twin, the number the
    /// device evaluation starts from (SPEC-LIT 120.3).
    #[test]
    fn the_matrix_triple_is_120_3h_for_each_of_the_four_names() {
        let m = box_host();
        let g64 = m.geom64();
        let internal = vec![Vec3::new(2.0, -1.0, 3.0); m.n_cells];

        let mut dmix = PatchFieldSpec {
            type_name: "directionMixed".into(),
            ref_value_v: vec![Vec3::new(1.0, 2.0, 3.0)],
            ref_gradient_v: vec![Vec3::new(0.5, -1.0, 2.0)],
            ..Default::default()
        };
        dmix.extra.insert(
            "valueFraction".into(),
            "uniform (1 0.1 0 0.5 0 0.25)".into(),
        );
        let slip = PatchFieldSpec {
            type_name: "partialSlip".into(),
            value_fraction: vec![0.3],
            ..Default::default()
        };
        let mut fns = PatchFieldSpec {
            type_name: "fixedNormalSlip".into(),
            ..Default::default()
        };
        fns.extra
            .insert("fixedValue".into(), "uniform (0.4 -0.7 1.1)".into());
        let mut fss = PatchFieldSpec {
            type_name: "fixedShearStress".into(),
            ..Default::default()
        };
        fss.extra.insert("tau".into(), "uniform (0.02 0.03 0)".into());

        let b = vector_boundary_with(
            &vf(&[
                (m.patches[0].name.as_str(), dmix),
                (m.patches[1].name.as_str(), slip),
                (m.patches[2].name.as_str(), fns),
                (m.patches[3].name.as_str(), fss),
            ]),
            &m,
            &internal,
            BcInputs {
                nu: Some(0.1),
                ..Default::default()
            },
        )
        .expect("builds");

        let tau = Vec3::new(0.02, 0.03, 0.0);
        let rs = [
            Vec3::new(1.0, 2.0, 3.0),
            Vec3::ZERO,
            Vec3::new(0.4, -0.7, 1.1),
            Vec3::ZERO,
        ];
        for (pi, r) in rs.into_iter().enumerate() {
            let p = &m.patches[pi];
            for i in 0..p.size {
                let f = p.start + i;
                assert_eq!(b.kind[f], BcKind::DirectionMixed as Label, "patch {pi}");
                // (120.3h): fr = (tr F - n.F.n)/2, recomputed in the build's
                // own Scalar from the dm block and the cast f64 normal.
                let sf = g64.b_sf[f];
                let a = (sf.x * sf.x + sf.y * sf.y + sf.z * sf.z).sqrt();
                let n = Vec3::new((sf.x / a) as Scalar, (sf.y / a) as Scalar, (sf.z / a) as Scalar);
                let d = &b.dm[12 * f..12 * f + 12];
                let nfn = n.x * (d[0] * n.x + d[1] * n.y + d[2] * n.z)
                    + n.y * (d[1] * n.x + d[3] * n.y + d[4] * n.z)
                    + n.z * (d[2] * n.x + d[4] * n.y + d[5] * n.z);
                let want_fr = (d[0] + d[3] + d[5] - nfn) / 2.0;
                assert_eq!(
                    b.fr[f].to_bits(),
                    want_fr.to_bits(),
                    "patch {pi} face {i}: fr is not (120.3h)"
                );
                assert_eq!(b.ref_value[f], r, "patch {pi} face {i}: refValue = r");
                // (120.3h): refGrad = g - the case's own vector, except
                // fixedShearStress's (120.3f), which is (I - n n).tau / nu.
                let want_g = match pi {
                    0 => Vec3::new(0.5, -1.0, 2.0),
                    3 => {
                        let t = tau - n * n.dot(tau);
                        Vec3::new(t.x / 0.1, t.y / 0.1, t.z / 0.1)
                    }
                    _ => Vec3::ZERO,
                };
                assert_eq!(b.ref_grad[f], want_g, "patch {pi} face {i}: refGrad = g");
                // The value seed is (120.3a) at the wall-adjacent cell.
                let u_p = internal[m.b_face_cells[f] as usize];
                let delta = g64.b_delta_coeffs[f] as Scalar;
                let want = crate::field::direction_mixed_value(d, u_p, delta);
                assert_eq!(
                    b.value[f].x.to_bits(),
                    want.x.to_bits(),
                    "patch {pi} face {i}: the value seed is not (120.3a)"
                );
                assert_eq!(b.value[f].y.to_bits(), want.y.to_bits());
                assert_eq!(b.value[f].z.to_bits(), want.z.to_bits());
            }
        }

        // The closed forms the four F's specialise to: `F = n n` twice gives
        // f_t = 0 exactly (fixedNormalSlip, fixedShearStress - a Neumann on
        // the tangential part, the point of the rewrite); partialSlip's
        // f_t is its f to round-off; and fixedShearStress's g is
        // (I - n n).tau / nu.
        let ymax = &m.patches[3];
        let f = ymax.start;
        assert_eq!(b.fr[f].to_bits(), (0.0 as Scalar).to_bits(), "F = n n sees f_t = 0");
        let sf = g64.b_sf[f];
        let a = (sf.x * sf.x + sf.y * sf.y + sf.z * sf.z).sqrt();
        let nn = Vec3::new((sf.x / a) as Scalar, (sf.y / a) as Scalar, (sf.z / a) as Scalar);
        let t = tau - nn * nn.dot(tau);
        assert_eq!(
            b.ref_grad[f],
            Vec3::new(t.x / 0.1, t.y / 0.1, t.z / 0.1),
            "fixedShearStress's g is (I - n n).tau/nu"
        );
        let xmax = &m.patches[1];
        assert!(
            (b.fr[xmax.start] - 0.3).abs() <= 1e-7,
            "partialSlip's f_t is its f: {}",
            b.fr[xmax.start]
        );

        // A SCALAR `valueFraction` reads as `F = f I` (SPEC-LIT 120.3): with
        // f = 1 the tensor is I, the matrix sees f_t = 1 - fixedValue - and
        // refValue is still r.
        let sp = PatchFieldSpec {
            type_name: "directionMixed".into(),
            ref_value_v: vec![Vec3::new(1.0, 2.0, 3.0)],
            value_fraction: vec![1.0],
            ..Default::default()
        };
        let b = vector_boundary(
            &vf(&[(m.patches[0].name.as_str(), sp)]),
            &m,
            &internal,
        )
        .expect("builds");
        let f = m.patches[0].start;
        assert_eq!(b.fr[f].to_bits(), (1.0 as Scalar).to_bits(), "F = I sees f_t = 1");
        assert_eq!(b.ref_value[f], Vec3::new(1.0, 2.0, 3.0));
    }

    /// `extrapolatedCalculated` is zeroGradient on any field, vector
    /// included.
    #[test]
    fn extrapolated_calculated_is_zero_gradient() {
        let m = box_host();
        let xmin = m.patches[0].name.clone();
        let internal = vec![Vec3::new(1.0, -2.0, 0.5); m.n_cells];
        let b = vector_boundary(
            &vf(&[(&xmin, PatchFieldSpec {
                type_name: "extrapolatedCalculated".into(),
                ..Default::default()
            })]),
            &m,
            &internal,
        )
        .expect("builds");
        for i in 0..m.patches[0].size {
            let f = m.patches[0].start + i;
            assert_eq!(b.kind[f], BcKind::ZeroGradient as Label);
            assert_eq!(b.fr[f], 0.0);
            assert_eq!(b.ref_grad[f], Vec3::ZERO);
        }
    }

    /// `partialSlip` packs (120.3c) - `F = f I + (1-f) n n`, `r = (I - n
    /// n).U_w + f n (n.U_w)`, `g = 0` - and its face value is (120.3b): with
    /// `U_w = 0`, the tangential part of `U_P` scaled by `1 - f`.
    #[test]
    fn partial_slip_seeds_the_slip_condition() {
        let m = box_host();
        let xmin = m.patches[0].name.clone();

        let sp = PatchFieldSpec {
            type_name: "partialSlip".into(),
            value_fraction: vec![0.25],
            ..Default::default()
        };
        let internal = vec![Vec3::new(2.0, -1.0, 3.0); m.n_cells];
        let b = vector_boundary(&vf(&[(&xmin, sp)]), &m, &internal).expect("builds");

        let p = &m.patches[0];
        let g64 = m.geom64();
        for i in 0..p.size {
            let f = p.start + i;
            assert_eq!(b.kind[f], BcKind::DirectionMixed as Label);
            // The matrix triple (120.3h): f_t = f, refValue = r = 0 at
            // U_w = 0, refGrad = 0.
            assert_eq!(b.fr[f].to_bits(), (0.25 as Scalar).to_bits());
            assert_eq!(b.ref_value[f], Vec3::ZERO);
            assert_eq!(b.ref_grad[f], Vec3::ZERO);

            // n, f64-normalised from the f64 b_sf (SPEC-LIT 120.3).
            let sf = g64.b_sf[f];
            let a = (sf.x * sf.x + sf.y * sf.y + sf.z * sf.z).sqrt();
            let (nx, ny, nz) = (sf.x / a, sf.y / a, sf.z / a);
            let u_p = internal[m.b_face_cells[f] as usize];

            // (120.3b) with U_w = 0: (1-f) times the tangential part. The
            // seed evaluates (120.3a) from the packed F, so the agreement
            // with (120.3b) is to round-off, not bitwise.
            let un = (nx * u_p.x as f64 + ny * u_p.y as f64 + nz * u_p.z as f64) as Scalar;
            let tang = u_p - Vec3::new(nx as Scalar, ny as Scalar, nz as Scalar) * un;
            let want = tang * 0.75;
            let got = b.value[f];
            assert!(
                (got.x - want.x).abs() <= 1e-12
                    && (got.y - want.y).abs() <= 1e-12
                    && (got.z - want.z).abs() <= 1e-12,
                "(120.3b) at U_w = 0: {got:?} against {want:?}"
            );

            // (120.3c): F = f I + (1-f) n n, r = 0, g = 0.
            let c = 0.75 as Scalar;
            let nn = Vec3::new(nx as Scalar, ny as Scalar, nz as Scalar);
            let want_dm = [
                0.25 + c * nn.x * nn.x,
                c * nn.x * nn.y,
                c * nn.x * nn.z,
                0.25 + c * nn.y * nn.y,
                c * nn.y * nn.z,
                0.25 + c * nn.z * nn.z,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ];
            assert!(
                b.dm[12 * f..12 * f + 12]
                    .iter()
                    .zip(want_dm)
                    .all(|(x, y)| (x - y).abs() <= 1e-6),
                "dm {:?} against (120.3c) {want_dm:?}",
                &b.dm[12 * f..12 * f + 12]
            );
        }
    }

    /// `fixedNormalSlip` is (120.3a) with `F = n n`, `r = U_n`, `g = 0`: the
    /// normal component fixed at `U_n`'s, the tangential part `U_P`'s own.
    #[test]
    fn fixed_normal_slip_fixes_the_normal_component() {
        let m = box_host();
        let xmin = m.patches[0].name.clone();

        let mut sp = PatchFieldSpec {
            type_name: "fixedNormalSlip".into(),
            ..Default::default()
        };
        sp.extra
            .insert("fixedValue".into(), "uniform (0.4 -0.7 1.1)".into());
        let internal = vec![Vec3::new(2.0, -1.0, 3.0); m.n_cells];
        let b = vector_boundary(&vf(&[(&xmin, sp)]), &m, &internal).expect("builds");

        let p = &m.patches[0];
        let g64 = m.geom64();
        let u_n = Vec3::new(0.4, -0.7, 1.1);
        for i in 0..p.size {
            let f = p.start + i;
            assert_eq!(b.kind[f], BcKind::DirectionMixed as Label);
            let sf = g64.b_sf[f];
            let a = (sf.x * sf.x + sf.y * sf.y + sf.z * sf.z).sqrt();
            let n = Vec3::new((sf.x / a) as Scalar, (sf.y / a) as Scalar, (sf.z / a) as Scalar);
            let u_p = internal[m.b_face_cells[f] as usize];
            // The matrix triple (120.3h): F = n n, so f_t = 0, refValue = U_n.
            assert_eq!(b.fr[f].to_bits(), (0.0 as Scalar).to_bits());
            assert_eq!(b.ref_value[f], u_n);
            assert_eq!(b.ref_grad[f], Vec3::ZERO);
            let u_b = b.value[f];
            assert!(
                (n.dot(u_b) - n.dot(u_n)).abs() <= 1e-12,
                "the normal component is U_n's: {} against {}",
                n.dot(u_b),
                n.dot(u_n)
            );
            let tang = |v: Vec3| v - n * n.dot(v);
            let (tb, tp) = (tang(u_b), tang(u_p));
            assert!(
                (tb.x - tp.x).abs() <= 1e-12
                    && (tb.y - tp.y).abs() <= 1e-12
                    && (tb.z - tp.z).abs() <= 1e-12,
                "the tangential part is U_P's own: {tb:?} against {tp:?}"
            );
        }
    }

    /// `fixedShearStress` packs (120.3f) - `F = n n`, `r = 0`,
    /// `g = (I - n n).tau / nu` - and refuses a missing `tau` or a setup
    /// given no `nu`, each BY NAME (SPEC-LIT 120.3).
    #[test]
    fn fixed_shear_stress_packs_tau_over_nu_and_refuses_the_rest_by_name() {
        let m = box_host();
        let xmin = m.patches[0].name.clone();
        let internal = vec![Vec3::new(2.0, -1.0, 3.0); m.n_cells];
        let mk = || {
            let mut sp = PatchFieldSpec {
                type_name: "fixedShearStress".into(),
                ..Default::default()
            };
            sp.extra.insert("tau".into(), "uniform (0.02 0 0)".into());
            sp
        };

        // No `nu` in the inputs: refused naming `nu`.
        let e = vector_boundary(&vf(&[(&xmin, mk())]), &m, &internal)
            .expect_err("no nu was given");
        assert!(e.to_string().contains("nu"), "{}", e);

        // No `tau` on the patch: refused naming `tau`.
        let e = vector_boundary_with(
            &vf(&[(&xmin, PatchFieldSpec {
                type_name: "fixedShearStress".into(),
                ..Default::default()
            })]),
            &m,
            &internal,
            BcInputs {
                nu: Some(0.1),
                ..Default::default()
            },
        )
        .expect_err("no tau was given");
        assert!(e.to_string().contains("tau"), "{}", e);

        // Both present: (120.3f), with the normal part of tau removed.
        let b = vector_boundary_with(
            &vf(&[(&xmin, mk())]),
            &m,
            &internal,
            BcInputs {
                nu: Some(0.1),
                ..Default::default()
            },
        )
        .expect("builds");
        let g64 = m.geom64();
        for i in 0..m.patches[0].size {
            let f = m.patches[0].start + i;
            assert_eq!(b.kind[f], BcKind::DirectionMixed as Label);
            let sf = g64.b_sf[f];
            let a = (sf.x * sf.x + sf.y * sf.y + sf.z * sf.z).sqrt();
            let n = Vec3::new((sf.x / a) as Scalar, (sf.y / a) as Scalar, (sf.z / a) as Scalar);
            let tau = Vec3::new(0.02, 0.0, 0.0);
            let t = tau - n * n.dot(tau);
            let want_dm = [
                n.x * n.x,
                n.x * n.y,
                n.x * n.z,
                n.y * n.y,
                n.y * n.z,
                n.z * n.z,
                0.0, 0.0, 0.0,
                t.x / 0.1,
                t.y / 0.1,
                t.z / 0.1,
            ];
            assert!(
                b.dm[12 * f..12 * f + 12]
                    .iter()
                    .zip(want_dm)
                    .all(|(x, y)| (x - y).abs() <= 1e-12),
                "dm {:?} against (120.3f) {want_dm:?}",
                &b.dm[12 * f..12 * f + 12]
            );
        }
    }

    /// A constant-`omega` `rotatingWallVelocity` is a fixedValue at (120.3g):
    /// `omega (I - n n).(a x (x_f - origin))`, computed in f64 from the f64
    /// face centres and normals (SPEC-LIT 120.3). A zero axis is refused.
    #[test]
    fn a_constant_rotating_wall_is_omega_cross_r() {
        let m = box_host();
        let xmin = m.patches[0].name.clone();
        let internal = vec![Vec3::ZERO; m.n_cells];

        let mut sp = PatchFieldSpec {
            type_name: "rotatingWallVelocity".into(),
            ..Default::default()
        };
        sp.extra.insert("omega".into(), "3".into());
        sp.extra.insert("origin".into(), "uniform (0.5 0.5 1)".into());
        sp.extra.insert("axis".into(), "uniform (0 0 2)".into());
        let b = vector_boundary(&vf(&[(&xmin, sp.clone())]), &m, &internal).expect("builds");

        let g64 = m.geom64();
        for i in 0..m.patches[0].size {
            let f = m.patches[0].start + i;
            assert_eq!(b.kind[f], BcKind::FixedValue as Label);
            assert_eq!(b.fr[f], 1.0);
            // (120.3g) again, in f64, from the mesh's own f64 geometry.
            let sf = g64.b_sf[f];
            let a = (sf.x * sf.x + sf.y * sf.y + sf.z * sf.z).sqrt();
            let n = sf * (1.0 / a);
            let xf = g64.b_cf[f];
            let c = DVec3::new(0.0, 0.0, 1.0).cross(xf - DVec3::new(0.5, 0.5, 1.0));
            let w = c - n * n.dot(c);
            let want = Vec3::new(
                (3.0 * w.x) as Scalar,
                (3.0 * w.y) as Scalar,
                (3.0 * w.z) as Scalar,
            );
            assert_eq!(b.ref_value[f], want, "(120.3g) on face {i}");
            assert_eq!(b.value[f], want);
        }

        // A zero axis is refused (SPEC-LIT 120.3).
        let mut bad = sp.clone();
        bad.extra.insert("axis".into(), "uniform (0 0 0)".into());
        let e = vector_boundary(&vf(&[(&xmin, bad)]), &m, &internal)
            .expect_err("a zero axis must be refused");
        assert!(e.to_string().contains("axis"), "{}", e);
    }

    /// `translatingWallVelocity` is `uniformFixedValue` with the key `U`
    /// (SPEC-LIT 120.3): a constant is its fixedValue twin, bitwise.
    #[test]
    fn translating_wall_velocity_is_its_value() {
        let m = box_host();
        let xmin = m.patches[0].name.clone();
        let internal = vec![Vec3::new(9.0, 9.0, 9.0); m.n_cells];

        let mut sp = PatchFieldSpec {
            type_name: "translatingWallVelocity".into(),
            ..Default::default()
        };
        sp.extra.insert("U".into(), "constant (0.1 0.2 0.3)".into());
        let b = vector_boundary(&vf(&[(&xmin, sp)]), &m, &internal).expect("builds");
        for i in 0..m.patches[0].size {
            let f = m.patches[0].start + i;
            assert_eq!(b.kind[f], BcKind::FixedValue as Label);
            assert_eq!(b.fr[f], 1.0);
            assert_eq!(b.ref_value[f], Vec3::new(0.1, 0.2, 0.3));
        }
    }

    /// The six names of SPEC-LIT 120.3 are VECTOR conditions and are refused
    /// by name on a scalar field - including the two that map to
    /// `FixedValue`, which is why the check is on the name.
    #[test]
    fn the_six_wall_names_are_refused_on_a_scalar_field() {
        let m = box_host();
        let xmin = m.patches[0].name.clone();
        for name in [
            "directionMixed",
            "partialSlip",
            "fixedNormalSlip",
            "fixedShearStress",
            "rotatingWallVelocity",
            "translatingWallVelocity",
        ] {
            let raw = named_scalar_field(
                "p",
                &xmin,
                PatchFieldSpec {
                    type_name: name.into(),
                    ..Default::default()
                },
            );
            let e = scalar_boundary(&raw, &m, &vec![0.0; m.n_cells])
                .expect_err("{name} is a vector condition");
            let msg = e.to_string();
            assert!(msg.contains("is a vector condition"), "{msg}");
            assert!(msg.contains(name), "{msg}");
        }
    }

    /// A `directionMixed` tensor list with the wrong number of symmTensors
    /// for the patch is an error naming both counts (SPEC-LIT 120.3).
    #[test]
    fn a_direction_mixed_tensor_with_the_wrong_count_is_refused() {
        let m = box_host();
        let xmin = m.patches[0].name.clone();
        let mut sp = PatchFieldSpec {
            type_name: "directionMixed".into(),
            ..Default::default()
        };
        sp.extra.insert(
            "valueFraction".into(),
            "nonuniform List<symmTensor> 3 ((1 0 0 1 0 1) (0.5 0 0 0.25 0 0.75))".into(),
        );
        let e = vector_boundary(&vf(&[(&xmin, sp)]), &m, &vec![Vec3::ZERO; m.n_cells])
            .expect_err("3 symmTensors on a 2-face patch");
        let msg = e.to_string();
        assert!(msg.contains("valueFraction"), "{msg}");
        assert!(msg.contains('3'), "{msg}");
        assert!(msg.contains('2'), "{msg}");
    }

    // ------------------------------------------------------------------
    //  SPEC-LIT 120.4 - the two outlets
    // ------------------------------------------------------------------

    /// `advective` is refused unless the caller sets `BcInputs::advective`,
    /// the promise that `field::advective` refreshes the condition every
    /// step (SPEC-LIT 120.4). No driver sets it today, so every driver
    /// refuses the name; with the opt-in the triple seeds zero-gradient.
    #[test]
    fn advective_is_refused_without_the_opt_in() {
        let m = box_host();
        let xmin = m.patches[0].name.clone();
        let internal = vec![0.0; m.n_cells];
        let raw = named_scalar_field("T", &xmin, spec("advective"));

        let e = scalar_boundary(&raw, &m, &internal)
            .expect_err("the opt-in is false by default");
        let msg = e.to_string();
        assert!(msg.contains("advective"), "{msg}");
        assert!(
            msg.contains(&format!("T: boundaryField/{xmin}")),
            "the refusal names field and patch: {msg}"
        );
        assert!(msg.contains("BcInputs::advective"), "{msg}");
        assert!(msg.contains("SPEC-LIT 120.4"), "{msg}");

        let b = scalar_boundary_with(
            &raw,
            &m,
            &internal,
            BcInputs {
                advective: true,
                ..Default::default()
            },
        )
        .expect("the opt-in lets it build");
        for i in 0..m.patches[0].size {
            let f = m.patches[0].start + i;
            assert_eq!(b.kind[f], BcKind::Advective as Label);
            assert_eq!(b.fr[f], 0.0, "seeded zero-gradient");
            assert_eq!(b.ref_value[f], 0.0);
            assert_eq!(b.ref_grad[f], 0.0);
        }

        // And the same refusal on a VECTOR field.
        let vraw = named_vector_field(&xmin, spec("advective"));
        let e = vector_boundary(&vraw, &m, &vec![Vec3::ZERO; m.n_cells])
            .expect_err("the vector setup refuses it too");
        assert!(e.to_string().contains("advective"), "{}", e);
    }

    /// `fieldInf` without `lInf` is an entry read by nothing - `K = w/lInf`
    /// only where the length is stated - and SPEC-LIT 120.4 refuses it,
    /// naming field, patch and key (SPEC-LIT 13.4). With `lInf` the pair
    /// lands on the patch's faces, and nothing off them.
    #[test]
    fn advective_fieldinf_without_linf_is_refused() {
        let m = box_host();
        let xmin = m.patches[0].name.clone();

        let mut orphan = spec("advective");
        orphan.extra.insert("fieldInf".into(), "uniform 0.5".into());
        let e = crate::field::advective::scalar_inflows(
            &named_scalar_field("T", &xmin, orphan),
            &m,
        )
        .expect_err("fieldInf without lInf must be refused");
        let msg = e.to_string();
        assert!(msg.contains("fieldInf"), "{msg}");
        assert!(
            msg.contains(&format!("T: boundaryField/{xmin}")),
            "the refusal names field and patch: {msg}"
        );
        assert!(msg.contains("SPEC-LIT 120.4"), "{msg}");

        // The stated pair: 1/lInf and fieldInf on the patch's faces, 0 off.
        let mut ok = spec("advective");
        ok.extra.insert("lInf".into(), "0.25".into());
        ok.extra.insert("fieldInf".into(), "2.0".into());
        let (inv, finf) = crate::field::advective::scalar_inflows(
            &named_scalar_field("T", &xmin, ok),
            &m,
        )
        .expect("builds");
        for i in 0..m.patches[0].size {
            let f = m.patches[0].start + i;
            assert!((inv[f] - 4.0).abs() <= 1e-12, "1/lInf on face {f}");
            assert_eq!(finf[f], 2.0);
        }
        let off = m.patches[0].start + m.patches[0].size;
        assert!(inv[off..].iter().all(|v| *v == 0.0));
        assert!(finf[off..].iter().all(|v| *v == 0.0));

        // A non-positive `lInf` is refused naming the key.
        let mut bad = spec("advective");
        bad.extra.insert("lInf".into(), "-1".into());
        let e = crate::field::advective::scalar_inflows(
            &named_scalar_field("T", &xmin, bad),
            &m,
        )
        .expect_err("lInf must be positive");
        assert!(e.to_string().contains("lInf"), "{}", e);
    }

    /// `outletInlet` seeds `fr = 0` - zero-gradient until a flux exists -
    /// at `outletValue`, and the entry is REQUIRED: a patch without one is
    /// an error naming the key, on a scalar field and on a vector field
    /// (SPEC-LIT 120.4, (120.4a)).
    #[test]
    fn outlet_inlet_needs_outlet_value() {
        let m = box_host();
        let xmin = m.patches[0].name.clone();
        let internal = vec![0.0; m.n_cells];

        let e = scalar_boundary(&named_scalar_field("T", &xmin, spec("outletInlet")), &m, &internal)
            .expect_err("no outletValue was given");
        let msg = e.to_string();
        assert!(msg.contains("outletValue"), "{msg}");
        assert!(
            msg.contains(&format!("T: boundaryField/{xmin}")),
            "the refusal names field and patch: {msg}"
        );
        assert!(msg.contains("SPEC-LIT 120.4"), "{msg}");

        let e = vector_boundary(&named_vector_field(&xmin, spec("outletInlet")), &m, &vec![Vec3::ZERO; m.n_cells])
            .expect_err("no vector outletValue was given");
        assert!(e.to_string().contains("outletValue"), "{}", e);

        // With the entry: fr = 0 at outletValue, refGrad = 0.
        let mut sp = spec("outletInlet");
        sp.outlet_value = vec![3.0];
        let b = scalar_boundary(&named_scalar_field("T", &xmin, sp), &m, &internal)
            .expect("builds");
        for i in 0..m.patches[0].size {
            let f = m.patches[0].start + i;
            assert_eq!(b.kind[f], BcKind::OutletInlet as Label);
            assert_eq!(b.fr[f], 0.0);
            assert_eq!(b.ref_value[f], 3.0);
            assert_eq!(b.ref_grad[f], 0.0);
            assert_eq!(b.value[f], internal[m.b_face_cells[f] as usize]);
        }

        let mut vsp = spec("outletInlet");
        vsp.outlet_value_v = vec![Vec3::new(1.0, 2.0, 3.0)];
        let vb = vector_boundary(&named_vector_field(&xmin, vsp), &m, &vec![Vec3::ZERO; m.n_cells])
            .expect("builds");
        for i in 0..m.patches[0].size {
            let f = m.patches[0].start + i;
            assert_eq!(vb.kind[f], BcKind::OutletInlet as Label);
            assert_eq!(vb.fr[f], 0.0);
            assert_eq!(vb.ref_value[f], Vec3::new(1.0, 2.0, 3.0));
        }
    }

    /// T-A5 (T20-TRB-02a D6): a k-based nut wall function is refused under
    /// SpalartAllmaras by patch and type; `nutLowReWallFunction` and an
    /// absent `nut` pass.
    #[test]
    fn sa_refuses_a_k_based_nut_wall_function() {
        let field = |plate: &str| -> RawScalarField {
            let mut f = RawScalarField { name: "nut".into(), ..Default::default() };
            for (p, t) in [("plate", plate), ("inlet", "calculated"), ("front", "empty")] {
                f.boundary.insert(
                    p.to_string(),
                    PatchFieldSpec { type_name: t.to_string(), ..Default::default() },
                );
            }
            f
        };
        let e = refuse_sa_nut_wall_functions(Some(&field("nutkWallFunction")), "0/nut")
            .expect_err("nutkWallFunction under SA is refused")
            .to_string();
        for needle in ["plate", "nutkWallFunction", "SpalartAllmaras", "nutLowReWallFunction"] {
            assert!(e.contains(needle), "{needle}: {e}");
        }
        assert!(refuse_sa_nut_wall_functions(Some(&field("nutUWallFunction")), "0/nut").is_err());
        assert!(refuse_sa_nut_wall_functions(Some(&field("nutLowReWallFunction")), "0/nut").is_ok());
        assert!(refuse_sa_nut_wall_functions(None, "0/nut").is_ok());
    }

    /// T-B8 (T20-TRB-04b, SPEC-LIT 162.5, R-K2): kEqn's subgrid `k` refuses
    /// `kLowReWallFunction` by patch and type; `kqRWallFunction` (zero
    /// gradient) and `fixedValue` pass.
    #[test]
    fn keqn_refuses_a_k_wall_function_by_name() {
        let field = |wall: &str| -> RawScalarField {
            let mut f = RawScalarField { name: "k".into(), ..Default::default() };
            for (p, t) in [("wallHi", wall), ("inlet", "fixedValue"), ("outlet", "zeroGradient")] {
                f.boundary.insert(
                    p.to_string(),
                    PatchFieldSpec { type_name: t.to_string(), ..Default::default() },
                );
            }
            f
        };
        let e = refuse_keqn_k_wall_types(&field("kLowReWallFunction"), "0/k")
            .expect_err("kLowReWallFunction under kEqn is refused")
            .to_string();
        println!("R-K2: {e}");
        assert_eq!(
            e,
            "0/k: patch \"wallHi\" gives k kLowReWallFunction, a RAS wall function \
             that sets k from a y+ law; kEqn's k is the subgrid energy, which vanishes at a resolved \
             no-slip wall (SPEC-LIT 162.5). Use fixedValue 0 (resolved wall) or zeroGradient (with \
             wernerWengleWallFunction on nut)"
        );
        assert!(refuse_keqn_k_wall_types(&field("kqRWallFunction"), "0/k").is_ok());
        assert!(refuse_keqn_k_wall_types(&field("fixedValue"), "0/k").is_ok());
    }
}
