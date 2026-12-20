// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! Transport of a passive scalar - the temperature that drives the buoyancy.
//!
//! Written from:
//!   H. Jasak, PhD thesis, Imperial College (1996), ch. 3 - the convection and
//!     diffusion operators this equation is assembled out of
//!   S. V. Patankar, *Numerical Heat Transfer and Fluid Flow* (1980), ch. 4-5
//!   B. E. Launder, D. B. Spalding, *Comput. Methods Appl. Mech. Eng.* 3
//!     (1974) 269 - the eddy-viscosity closure `nu_t` comes from
//!   W. M. Kays, *J. Heat Transfer* 116 (1994) 284 - the turbulent Prandtl
//!     number and why 0.85 is the usual value for a wall-bounded gas
//!   ofgpu `SPEC-LIT.md` §3 (operators) and §9 (what the temperature is for)
//! No GPL-licensed source was consulted.
//!
//! # The equation
//!
//! ```text
//! ddt(psi) + div(phi, psi) - laplacian(alpha_eff, psi) = 0
//! alpha_eff = nu/Pr + nu_t/Pr_t
//! ```
//!
//! There is no source term at all: a passive scalar is carried by the flux and
//! spread by the diffusivity, and nothing else happens to it. That makes this
//! the smallest possible complete transport equation, and the reason it is
//! worth its own module is not its complexity but its *coupling* - it is what
//! carries the temperature that [`crate::momentum::BuoyancyCoeffs`] turns into
//! a body force, so an error here shows up as a plume that does not rise.
//!
//! # Why it is built on [`RasCore`]
//!
//! `RasCore::assemble_transport` already discretises
//! `ddt + div(phi, ·) - laplacian(nu + r_sigma·nu_t, ·)` with the scheme,
//! bounding and non-orthogonal correction the case asked for. The turbulent
//! diffusivity wanted here has exactly that shape once the laminar part is
//! read as `nu/Pr` and the reciprocal Schmidt number as `1/Pr_t`:
//!
//! ```text
//! nu' + r_sigma·nu_t   with   nu' = nu/Pr ,  r_sigma = 1/Pr_t
//! ```
//!
//! so the same tested assembly serves, and a change to the convection scheme
//! or to the boundary treatment cannot apply to `k` and quietly miss `T`.
//!
//! `RasCore` takes its linear solver from `k_solver` and its relaxation from
//! `k_relax`, because [`TurbulenceControls`] has no slot for a passive scalar.
//! A driver that wants `T` to have its own `fvSolution` entries overwrites
//! exactly those two fields on a copy of the controls.

use crate::device::{DevBuf, Gpu};
use crate::error::{Error, Result};
use crate::field::{GpuScalarField, GpuSurfaceScalarField};
use crate::field_ops;
use crate::io::case::{SolverControls, TurbulenceControls, WallFunctionCoeffs};
use crate::ldu::GpuLduMatrix;
use crate::mesh::{GpuMesh, HostMesh};
use crate::solver::SolverPerformance;
use crate::io::schemes::DivEntry;
use crate::turbulence::{continues_without_an_open_step, FlowState, RasCore, StepPass};
use crate::Scalar;

// ==========================================================================
//  Coefficients
// ==========================================================================

/// The two Prandtl numbers the effective diffusivity is built from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalarTransportCoeffs {
    /// Molecular Prandtl number, a property of the fluid. 0.71 is air at
    /// ambient conditions.
    pub pr: Scalar,
    /// Turbulent Prandtl number, a property of the *model*. 0.85 is the value
    /// Kays (1994) reports for wall-bounded flow of a gas, and is what the
    /// buoyant tutorials carry.
    pub prt: Scalar,
}

impl Default for ScalarTransportCoeffs {
    fn default() -> Self {
        Self { pr: 0.71, prt: 0.85 }
    }
}

impl ScalarTransportCoeffs {
    /// The laminar half of `alpha_eff`.
    pub fn alpha_laminar(&self, nu: Scalar) -> Scalar {
        nu / self.pr
    }

    /// `1/Pr_t`, which is what multiplies `nu_t`.
    pub fn r_prt(&self) -> Scalar {
        1.0 / self.prt
    }

    fn validate(&self) -> Result<()> {
        if !(self.pr > 0.0) || !self.pr.is_finite() {
            return Err(Error::Config(format!(
                "Pr is {}; alphaEff = nu/Pr needs a positive Prandtl number",
                self.pr
            )));
        }
        if !(self.prt > 0.0) || !self.prt.is_finite() {
            return Err(Error::Config(format!(
                "Prt is {}; alphaEff = nu/Pr + nut/Prt needs a positive \
                 turbulent Prandtl number",
                self.prt
            )));
        }
        Ok(())
    }
}

// ==========================================================================
//  Statistics
// ==========================================================================

/// What a weighted pass over a cell field found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stats {
    pub min: Scalar,
    pub max: Scalar,
    /// `sum(w·v)/sum(w)`.
    pub mean: Scalar,
}

/// `min`, `max` and the weighted mean of a cell field.
///
/// The weights are normally the cell volumes, which is the only mean that
/// means anything on a graded mesh: an unweighted average over cells counts a
/// 1 mm cell in a refined corner as heavily as a 10 cm cell in the far field,
/// and on a plume mesh - where the refinement is exactly where the interesting
/// values are - that is off by a large factor and always in the same
/// direction.
///
/// `min` and `max` are unweighted, because an extremum is an extremum.
///
/// A negative or non-finite weight is refused rather than skipped: it means
/// the caller passed the wrong array, and silently averaging over the rest
/// would hide that.
pub fn weighted_stats(values: &[Scalar], weights: &[Scalar]) -> Result<Stats> {
    if values.len() != weights.len() {
        return Err(Error::Config(format!(
            "weighted_stats: {} values against {} weights",
            values.len(),
            weights.len()
        )));
    }
    if values.is_empty() {
        return Err(Error::Config(
            "weighted_stats: nothing to average".to_string(),
        ));
    }

    let mut min = values[0];
    let mut max = values[0];
    let mut num: f64 = 0.0;
    let mut den: f64 = 0.0;

    for (&v, &w) in values.iter().zip(weights) {
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
        if !(w >= 0.0) || !w.is_finite() {
            return Err(Error::Config(format!(
                "weighted_stats: weight {w} is not a usable weight"
            )));
        }
        num += f64::from(w) * f64::from(v);
        den += f64::from(w);
    }

    // Zero total weight can only happen on a mesh of zero-volume cells, which
    // is a broken mesh; the unweighted mean is the only defensible answer and
    // is better than a NaN.
    let mean = if den > 0.0 {
        (num / den) as Scalar
    } else {
        let s: f64 = values.iter().map(|&v| f64::from(v)).sum();
        (s / values.len() as f64) as Scalar
    };

    Ok(Stats { min, max, mean })
}

// ==========================================================================
//  The equation
// ==========================================================================

/// **SPEC-LIT §86.** The three device arrays a mass-weighted equation needs
/// that a volumetric one does not.
///
/// Allocated ONCE, by [`ScalarTransport::use_mass_weighting`], so that §81's
/// capture stance is unchanged: the per-iteration path below allocates
/// nothing, and a graph replay reuses these buffers rather than recording a
/// MEM_ALLOC node that would reallocate on every replay.
struct MassState {
    /// `rho_f`, `[n_if]`/`[n_bf]` - `interpolate_linear` of §25's `rho`.
    ///
    /// The SAME function on the SAME field §26's `Energy::update_k_eff`
    /// interpolates its own `rho_face` with, which is what §86.2 means by
    /// "shares the flux": not a pointer to one buffer, but one construction,
    /// so `phi_conv = cp * (phi * rho_f)` and `phi_m = phi * rho_f` are the
    /// same product to the last bit. `the_species_mass_flux_is_the_energy_
    /// equation_s_own` measures that rather than asserting it.
    rho_face: GpuSurfaceScalarField,

    /// `phi_m = rho_f * phi`, `[n_if]`/`[n_bf]` - the mass flux, kg/s.
    phi_m: GpuSurfaceScalarField,

    /// `[n_cells]` (86.4)'s `a_N rho + a_0 rho^0 + a_00 rho^00`.
    cont_ddt: DevBuf<Scalar>,
}

/// **SPEC-LIT §133.17.** The laminar half of the effective diffusivity read
/// per cell and boundary face from a field instead of the constant
/// `coeffs().alpha_laminar(nu)`. Allocated once by
/// [`ScalarTransport::use_laminar_diffusivity`].
struct LamState {
    /// m2/s; `f` per cell, `bf` per boundary face.
    field: GpuScalarField,
    k: crate::mixdiff::MixDiffKernels,
}

/// One transported passive scalar, resident on the device.
pub struct ScalarTransport<'m> {
    core: RasCore<'m>,
    coeffs: ScalarTransportCoeffs,
    psi: GpuScalarField,

    /// This field's own `divSchemes` entry - `div(phi,T)` for a temperature.
    ///
    /// Defaults to the turbulence controls' `div(phi,k)` entry, which is what
    /// a driver that does not read `fvSchemes` gets; a driver that does calls
    /// [`ScalarTransport::set_convection`] with the field's own entry.
    conv: DivEntry,

    /// Volumetric sources on this equation - SPEC-LIT §18.
    ///
    /// Empty by default, which is exactly the equation this struct used to
    /// solve. What it adds is the ability for a source to be a HEAT RELEASE
    /// rather than only a hot inlet: until this existed there was no way to
    /// put a watt into any equation in the solver.
    sources: crate::sources::SourceSet,
    srck: crate::sources::SourceKernels,

    /// **SPEC-LIT §86.** `None` is `ddt(psi) + div(phi, psi)` with a
    /// VOLUMETRIC `phi` - the constant-density equation, which is every line
    /// this struct had before §86 and is what every measurement recorded in
    /// this document was taken with. `Some` is `d(rho psi)/dt + div(rho u,
    /// psi)`.
    ///
    /// The mode is a field rather than a per-call argument on purpose: an
    /// equation that is mass-weighted on one iteration and volumetric on the
    /// next would have an `f0` in the wrong currency, and the two would be
    /// indistinguishable afterwards.
    mass: Option<MassState>,

    /// **SPEC-LIT §133.17.** `None` reads the constant
    /// `coeffs().alpha_laminar(nu)`, every line this struct had before;
    /// `Some` reads the laminar diffusivity per cell and boundary face from
    /// its field (mass-weighted equations only).
    lam: Option<LamState>,

    /// SPEC-LIT 139.5 (PAR-11): this equation's solve through a part's SPMD
    /// Krylov. `None` keeps [`crate::solver::solve`], and every launch this
    /// struct ever made, bit for bit.
    route: Option<Box<dyn crate::momentum::ComponentRoute + 'm>>,
    /// SPEC-LIT 139.5: this field's halo + boundary evaluation on a part,
    /// over [`crate::distflow::RankCtx`]. `None` keeps the rank-local
    /// `correct_boundary_conditions` this struct always ran.
    exchange: Option<Box<dyn crate::distflow::FlowExchange + 'm>>,

    /// SPEC-LIT 13.3 (T20-TS-02): has [`Self::begin_time_step`] opened the
    /// step the next `correct` is to use? The step counter and its "opened"
    /// record live in [`RasCore`] (`open_time_step`/`restart_time_steps`),
    /// the one owner the RAS models share.
    caller_opened: bool,
}

impl<'m> ScalarTransport<'m> {
    /// `name` is what the field is called on disk - `"T"` for a temperature.
    ///
    /// No boundary face is a wall-function face: a passive scalar has no wall
    /// function in this solver, so the wall-adjacent rows are left to whatever
    /// the field's own boundary condition says. That is what the empty mask
    /// below expresses, and it is why [`RasCore::solve_equation`] is always
    /// called here with `constrain_walls = false`.
    pub fn new(
        gpu: &Gpu,
        hm: &HostMesh,
        m: &'m GpuMesh,
        name: &str,
        coeffs: ScalarTransportCoeffs,
        ctrl: TurbulenceControls,
    ) -> Result<Self> {
        coeffs.validate()?;

        // A passive scalar has no wall treatment of any kind: neither a
        // constrained wall cell nor a wall value for nu_t.
        let no_wall_functions = crate::field_setup::WallFaces::none(hm.n_boundary_faces);
        let no_roughness = crate::field_setup::NutRoughness::none(hm.n_boundary_faces);
        let core = RasCore::new(
            gpu,
            hm,
            m,
            ctrl,
            WallFunctionCoeffs::default(),
            &no_wall_functions,
            &no_roughness,
        )?;

        Ok(Self {
            conv: core.controls().k_conv(),
            core,
            coeffs,
            psi: GpuScalarField::zeros(gpu, m, name)?,
            sources: crate::sources::SourceSet::new(),
            srck: crate::sources::SourceKernels::new(gpu)?,
            mass: None,
            lam: None,
            route: None,
            exchange: None,
            caller_opened: false,
        })
    }

    /// Use this field's own `divSchemes` entry.
    ///
    /// SPEC-LIT §11.7: every equation is discretised by the entry that names
    /// it. `div(phi,T)` is not `div(phi,k)`, and a driver that has read the
    /// case must say so.
    pub fn set_convection(&mut self, conv: DivEntry) {
        self.conv = conv;
    }

    /// **SPEC-LIT §86.** Integrate this equation in `rho psi` rather than in
    /// `psi`, from the next [`Self::correct_with_density`] on.
    ///
    /// Allocates the three arrays of [`MassState`] once, here, and never
    /// again - §81. After this, [`Self::correct`] and
    /// [`Self::correct_with_source`] are REFUSED by name rather than silently
    /// running the volumetric equation, because a mass-weighted field whose
    /// old level was integrated volumetrically is not a field about anything.
    ///
    /// Idempotent: calling it twice keeps the buffers already built.
    pub fn use_mass_weighting(&mut self, gpu: &Gpu) -> Result<()> {
        if self.mass.is_some() {
            return Ok(());
        }
        // SPEC-LIT 139.5 (PAR-11): the same refusal `set_exchange` makes,
        // for a weighting asked for after the exchange was set.
        if self.exchange.is_some() {
            return Err(Error::Config(
                "distflow: a decomposed ScalarTransport cannot run the \
                 mass-weighted equation - rho's halo has no exchange yet \
                 (PAR-11)"
                    .to_string(),
            ));
        }
        let m = self.core.mesh;
        self.mass = Some(MassState {
            rho_face: GpuSurfaceScalarField::zeros(gpu, m, "rhof")?,
            phi_m: GpuSurfaceScalarField::zeros(gpu, m, "phiM")?,
            // SPEC-LIT 139.1: a cell buffer, so it carries the halo.
            cont_ddt: gpu.zeros(m.n_local().max(1))?,
        });
        Ok(())
    }

    /// Is this equation integrated in `rho psi` (SPEC-LIT §86)?
    pub fn is_mass_weighted(&self) -> bool {
        self.mass.is_some()
    }

    /// SPEC-LIT §133.17: read the laminar half of the effective diffusivity
    /// per cell and boundary face from a field (m2/s) instead of
    /// `coeffs().alpha_laminar(nu)`. Mass-weighted equations only (refused
    /// otherwise, by name); refused with an exchange (a decomposed run).
    /// Allocates the field (zeros) and the kernels once; a second call keeps
    /// them.
    pub fn use_laminar_diffusivity(&mut self, gpu: &Gpu) -> Result<()> {
        if self.lam.is_some() {
            return Ok(());
        }
        if self.exchange.is_some() {
            return Err(Error::Config(
                "distflow: use_laminar_diffusivity on a decomposed ScalarTransport - the \
                 per-cell laminar diffusivity has no halo exchange (SPEC-LIT 133.17)"
                    .to_string(),
            ));
        }
        if self.mass.is_none() {
            return Err(Error::Config(format!(
                "use_laminar_diffusivity: \"{}\" is a constant-density equation; the \
                 per-cell laminar diffusivity is built for the mass-weighted one only - \
                 call use_mass_weighting first (SPEC-LIT 133.17, §86)",
                self.psi.name
            )));
        }
        let m = self.core.mesh;
        let name = format!("{}LamD", self.psi.name);
        self.lam = Some(LamState {
            field: GpuScalarField::zeros(gpu, m, &name)?,
            k: crate::mixdiff::MixDiffKernels::new(gpu)?,
        });
        Ok(())
    }

    /// The laminar diffusivity field of [`Self::use_laminar_diffusivity`]
    /// (m2/s, cells and boundary faces), for the caller to fill; `None`
    /// before that call.
    pub fn laminar_diffusivity_mut(&mut self) -> Option<&mut GpuScalarField> {
        self.lam.as_mut().map(|l| &mut l.field)
    }

    /// Does this equation read its laminar diffusivity from a field
    /// (SPEC-LIT §133.17)?
    pub fn has_laminar_diffusivity(&self) -> bool {
        self.lam.is_some()
    }

    /// The mass flux `phi_m = rho_f phi` this equation last convected with -
    /// `None` unless [`Self::use_mass_weighting`] was called and a
    /// `correct` has run since. SPEC-LIT §86.2.
    pub fn mass_flux(&self) -> Option<&GpuSurfaceScalarField> {
        self.mass.as_ref().map(|mw| &mw.phi_m)
    }

    /// The face density `rho_f` this equation last built - SPEC-LIT §86.2.
    pub fn face_density(&self) -> Option<&GpuSurfaceScalarField> {
        self.mass.as_ref().map(|mw| &mw.rho_face)
    }

    /// (86.4)'s `a_N rho + a_0 rho^0 + a_00 rho^00`, `[n_cells]` - the ddt
    /// half of the discrete continuity residual, as the last assembly used
    /// it. `None` on a constant-density equation, where it does not exist.
    pub fn continuity_ddt(&self) -> Option<&DevBuf<Scalar>> {
        self.mass.as_ref().map(|mw| &mw.cont_ddt)
    }

    pub fn field(&self) -> &GpuScalarField {
        &self.psi
    }

    /// The volumetric sources on this equation - SPEC-LIT §18.
    ///
    /// Push a [`crate::sources::Source`] here and it is applied every
    /// iteration, after the equation's own terms and before relaxation, which
    /// is where every other source in the solver goes in.
    pub fn sources_mut(&mut self) -> &mut crate::sources::SourceSet {
        &mut self.sources
    }

    pub fn sources(&self) -> &crate::sources::SourceSet {
        &self.sources
    }

    pub fn field_mut(&mut self) -> &mut GpuScalarField {
        &mut self.psi
    }

    pub fn coeffs(&self) -> &ScalarTransportCoeffs {
        &self.coeffs
    }

    pub fn controls(&self) -> &TurbulenceControls {
        &self.core.ctrl
    }

    /// The assembled system, for a caller that wants to probe it.
    pub fn matrix(&self) -> &GpuLduMatrix {
        &self.core.a
    }

    /// Evaluate the boundary faces and seed the old-time level from the
    /// initial field.
    ///
    /// Without the second half, the first transient step differences against
    /// whatever `f0` was allocated with - zero - and a 1173 K inlet arrives as
    /// an enormous spurious ddt source.
    ///
    /// It also restarts the step count (SPEC-LIT 13.3, 105.17): the step
    /// counter of the ddt term returns to 0 and no step counts as opened, so
    /// the next [`Self::correct`] is a first step again - under `backward`
    /// the Euler row (105.16), `psi^{n-2}` not being read.
    pub fn initialise(&mut self, gpu: &Gpu) -> Result<()> {
        // SPEC-LIT 139.5: the part's halo + boundary evaluation when an
        // exchange is set, the rank-local call otherwise.
        match self.exchange.as_deref_mut() {
            Some(x) => x.field(gpu, &self.core.fld, &mut self.psi, self.core.mesh)?,
            None => field_ops::correct_boundary_conditions(
                gpu,
                &self.core.fld,
                &mut self.psi,
                self.core.mesh,
            )?,
        }
        field_ops::store_old_time(gpu, &self.core.fld, &mut self.psi)?;
        self.core.restart_time_steps();
        self.caller_opened = false;
        Ok(())
    }

    /// Open one time step (SPEC-LIT 13.3, T20-TS-01): close the step the
    /// previous call took when there was one, then rotate the old levels.
    ///
    /// Under `backward` (the one scheme that reads `psi^{n-2}`) that is
    /// `f00 <- f0 <- f` through [`field_ops::advance_time_levels`], in that
    /// order; every other scheme refreshes `f0 <- f` only, with the launch it
    /// has always made, so Euler, steady and `localEuler` are launch for
    /// launch what they were. `deltaT` is constant here, so the next step's
    /// size is the current one.
    fn open_time_step(&mut self, gpu: &Gpu) -> Result<()> {
        self.core.open_time_step(self.core.ddt.state.dt);
        if self.core.ddt.scheme.needs_second_old_level() {
            field_ops::advance_time_levels(gpu, &self.core.fld, &mut self.psi)?;
        } else {
            field_ops::store_old_time(gpu, &self.core.fld, &mut self.psi)?;
        }
        Ok(())
    }

    /// SPEC-LIT 13.3 (T20-TS-02): open this field's next time step now, for
    /// a caller that must read the opening levels before the solve; the next
    /// correct uses this opening instead of opening its own.
    ///
    /// The counter first ([`RasCore::open_time_step`]), then
    /// `f00 <- f0 <- f` under EVERY scheme. Under Euler that is one launch
    /// more than [`Self::open_time_step`]'s `store_old_time`, deliberately:
    /// these are the two launches a caller made when it rotated the levels
    /// itself, so its Euler run stays bitwise, and a caller that reads the
    /// opening levels (lowmach's mixture density, SPEC-LIT 133.10) needs
    /// both. A second begin before a `correct` has used the first is refused
    /// by name and changes nothing. Nothing at all on an empty mesh.
    pub fn begin_time_step(&mut self, gpu: &Gpu) -> Result<()> {
        if self.core.mesh.n_cells == 0 {
            return Ok(());
        }
        if self.caller_opened {
            return Err(Error::Config(format!(
                "ScalarTransport::begin_time_step: \"{}\" already has an \
                 opened time step that no correct has used; one \
                 begin_time_step opens one step for the next correct \
                 (SPEC-LIT 13.3). Alternative: call correct before opening \
                 the next step.",
                self.psi.name
            )));
        }
        self.core.open_time_step(self.core.ddt.state.dt);
        field_ops::advance_time_levels(gpu, &self.core.fld, &mut self.psi)?;
        self.caller_opened = true;
        Ok(())
    }

    /// One implicit step, or one outer iteration if the run is steady.
    ///
    /// `nut` is the eddy viscosity the *momentum* equation was solved with -
    /// the standard segregated lag. Copying it in rather than sharing a
    /// reference is what lets this equation be assembled by the same
    /// [`RasCore`] the turbulence models use, whose `nu_t` is its own.
    ///
    /// **One call is one time step of `deltaT`** (SPEC-LIT 13.3, T20-TS-01):
    /// the call opens the step itself, on entry. Every scheme but `backward`
    /// refreshes the old level (`f0 <- f`); under `backward` the two old
    /// levels rotate (`f00 <- f0 <- f`) and the step counter of the ddt term
    /// advances from the second call on, so the first call after
    /// construction or [`Self::initialise`] takes the Euler row (105.16) and
    /// every later one is BDF2. Calling this twice in one time step
    /// therefore advances the scalar by two steps of `deltaT`, the same
    /// convention `KEpsilon::correct` follows, and drivers document it. A
    /// driver that runs several outer passes in one step makes its later
    /// passes [`Self::correct_pass`] with `StepPass::Continues`, which opens
    /// nothing (T20-PLM-01). A
    /// caller never rotates `psi`'s time levels itself (a second rotation
    /// would collapse `f00` onto `f0` and make BDF2 first order again); a
    /// caller that must read the opening levels before the solve calls
    /// [`Self::begin_time_step`], and this call then uses that opening.
    pub fn correct(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
        nut: &GpuScalarField,
    ) -> Result<SolverPerformance> {
        self.correct_with_source(gpu, flow, nut, None)
    }

    /// [`Self::correct_with_source`] with SPEC-LIT §86's density.
    ///
    /// `rho` must be `Some` exactly when [`Self::use_mass_weighting`] was
    /// called, and `None` exactly when it was not. Neither mismatch is
    /// tolerated silently: running the volumetric equation because the caller
    /// forgot the density, or ignoring a density because the equation was
    /// never switched, are both the one-field-for-another substitution §13.4
    /// exists to refuse.
    ///
    /// `rho.f`, `rho.f0` and `rho.f00` are read - the three time levels §25's
    /// `GasState` already advances beside `T`.
    pub fn correct_with_density(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
        nut: &GpuScalarField,
        su: Option<&DevBuf<Scalar>>,
        rho: Option<&GpuScalarField>,
    ) -> Result<SolverPerformance> {
        match (self.mass.is_some(), rho) {
            (false, None) => self.correct_with_source(gpu, flow, nut, su),
            (true, Some(rho)) => self.correct_mass_weighted(gpu, flow, nut, su, rho),
            (true, None) => Err(Error::Config(format!(
                "\"{}\" is integrated in rho*psi (SPEC-LIT §86) and was \
                 corrected without a density. Alternative: pass the §25 \
                 GasState's rho, or do not call use_mass_weighting.",
                self.psi.name
            ))),
            (false, Some(_)) => Err(Error::Config(format!(
                "\"{}\" was handed a density but is the constant-density \
                 equation (SPEC-LIT §86): the rho would be read by nothing. \
                 Alternative: call use_mass_weighting first.",
                self.psi.name
            ))),
        }
    }

    /// [`Self::correct`] with one extra whole-field explicit source,
    /// `fvm_su(su, +1)` - a formation/destruction term computed per cell.
    ///
    /// `SourceSet` (SPEC-LIT §18) carries CONSTANT-per-zone terms and is the
    /// right shape for a heater or a fixed-value constraint; such a source is
    /// a whole field recomputed every iteration from the local state, which
    /// has no zone and no constant. Rather than widen `SourceTerm` with a
    /// variant only one caller can build, this takes the array directly.
    ///
    /// `None` is [`Self::correct`], and the two share this body, so the
    /// no-source path is the same arithmetic it always was - the `if let`
    /// below is the whole difference.
    pub fn correct_with_source(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
        nut: &GpuScalarField,
        su: Option<&DevBuf<Scalar>>,
    ) -> Result<SolverPerformance> {
        self.correct_constant_density(gpu, flow, nut, su, StepPass::Opens)
    }

    /// [`Self::correct`] as one outer pass of a time step (SPEC-LIT 13.3,
    /// T20-PLM-01). `Opens` is `correct`, call for call; `Continues`
    /// re-solves the step the last `Opens` opened (or refuses, R-P1/R-P2).
    /// The constant-density, no-source entry: a mass-weighted transport gets
    /// [`Self::correct_with_source`]'s refusal, for both passes.
    pub fn correct_pass(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
        nut: &GpuScalarField,
        pass: StepPass,
    ) -> Result<SolverPerformance> {
        self.correct_constant_density(gpu, flow, nut, None, pass)
    }

    /// [`Self::correct_with_source`]'s body, with the pass
    /// [`Self::correct_pass`] names (T20-PLM-01).
    fn correct_constant_density(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
        nut: &GpuScalarField,
        su: Option<&DevBuf<Scalar>>,
        pass: StepPass,
    ) -> Result<SolverPerformance> {
        if self.mass.is_some() {
            return Err(Error::Config(format!(
                "\"{}\" is integrated in rho*psi (SPEC-LIT §86) and this \
                 entry point solves the constant-density equation. \
                 Alternative: correct_with_density, which takes §25's rho.",
                self.psi.name
            )));
        }
        self.correct_inner(gpu, flow, nut, su, None, pass)
    }

    /// [`Self::correct_with_source`] on the mass-weighted equation -
    /// SPEC-LIT §86.3. Reached only through [`Self::correct_with_density`],
    /// which is what checks that the mode and the argument agree.
    fn correct_mass_weighted(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
        nut: &GpuScalarField,
        su: Option<&DevBuf<Scalar>>,
        rho: &GpuScalarField,
    ) -> Result<SolverPerformance> {
        self.correct_inner(gpu, flow, nut, su, Some(rho), StepPass::Opens)
    }

    /// The one body both of the above run.
    ///
    /// `rho = None` is every line this function had before SPEC-LIT §86 -
    /// the three `if let`/`match` arms below are the whole difference, so the
    /// constant-density path is bitwise what it was BY CONSTRUCTION and not
    /// because two runs were compared (§86.6).
    fn correct_inner(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
        nut: &GpuScalarField,
        su: Option<&DevBuf<Scalar>>,
        rho: Option<&GpuScalarField>,
        pass: StepPass,
    ) -> Result<SolverPerformance> {
        let m = self.core.mesh;
        let n = m.n_cells;
        if n == 0 {
            return Ok(SolverPerformance::default());
        }

        // The time step this call is: counter, then level rotation. The
        // non-orthogonal passes below stay inside it. A step a caller opened
        // through `begin_time_step` is used as it stands (SPEC-LIT 13.3). A
        // `StepPass::Continues` pass opens nothing: it re-solves the step the
        // last `Opens` pass opened, and refuses (R-P2, then R-P1) before any
        // launch when there is none to re-solve (T20-PLM-01).
        match pass {
            StepPass::Opens => {
                if self.caller_opened {
                    self.caller_opened = false;
                } else {
                    self.open_time_step(gpu)?;
                }
            }
            StepPass::Continues => {
                if self.caller_opened {
                    return Err(Error::Config(format!(
                        "ScalarTransport::correct_pass (\"{}\"): begin_time_step opened a \
                         time step that no correct has used, and a StepPass::Continues \
                         pass would leave it unused (SPEC-LIT 13.3). Alternative: make \
                         the step's first pass StepPass::Opens, which uses that opening.",
                        self.psi.name
                    )));
                }
                if !self.core.step_is_open() {
                    let who = format!("ScalarTransport::correct_pass (\"{}\")", self.psi.name);
                    return Err(continues_without_an_open_step(&who));
                }
            }
        }

        // The eddy viscosity the momentum equation used, boundary values and
        // all: on a wall those are what a wall function wrote, so the wall
        // thermal diffusivity is nu_t,wall/Pr_t - the standard equilibrium
        // treatment of the thermal layer.
        {
            let RasCore { fld, nut: dst, .. } = &mut self.core;
            field_ops::copy_field(gpu, fld, &mut dst.f, &nut.f, n)?;
            field_ops::copy_field(gpu, fld, &mut dst.bf, &nut.bf, m.n_boundary_faces)?;
        }

        // SPEC-LIT §86.2: the mass flux, rebuilt from THIS iteration's rho.
        //
        //     rho_f  = interpolate_linear(rho)          <- §26's own face rho
        //     phi_m  = phi * rho_f                      <- kg/s
        //
        // `phi` is the ONE conservative volumetric flux §14's pressure
        // equation produced and §19 requirement 3 insists every species share;
        // multiplying it by the face density is what makes the equation's
        // convection `div(rho u Y)` rather than `div(u Y)`. Nothing here
        // allocates: the two surface fields were built by
        // `use_mass_weighting` (§81).
        if let Some(rho) = rho {
            let ScalarTransport { core, mass, .. } = self;
            let mw = mass.as_mut().expect("correct_mass_weighted implies Some");
            crate::fv::interpolate_linear(gpu, &core.fv, &mut mw.rho_face, rho, m)?;

            field_ops::copy_field(gpu, &core.fld, &mut mw.phi_m.f, &flow.phi.f, m.n_internal_faces)?;
            field_ops::multiply_field(
                gpu,
                &core.fld,
                &mut mw.phi_m.f,
                &mw.rho_face.f,
                m.n_internal_faces,
            )?;
            field_ops::copy_field(gpu, &core.fld, &mut mw.phi_m.bf, &flow.phi.bf, m.n_boundary_faces)?;
            field_ops::multiply_field(
                gpu,
                &core.fld,
                &mut mw.phi_m.bf,
                &mw.rho_face.bf,
                m.n_boundary_faces,
            )?;

            // (86.4)'s continuity coefficient, read by the bounded correction.
            let MassState { cont_ddt, .. } = mw;
            core.ddt.rho_continuity(gpu, cont_ddt, m, &rho.f, &rho.f0, &rho.f00)?;
        }

        // alphaEff = nu/Pr + nut/Prt, expressed in the (nu, r_sigma) form
        // `RasCore` already knows how to build.
        let thermal = FlowState {
            u: flow.u,
            phi: match &self.mass {
                None => flow.phi,
                // SPEC-LIT §86.3: from here down every convective term - the
                // scheme weights, `fvm_div_gauss`, the bounded correction, the
                // deferred correction, `localEuler`'s step - reads the MASS
                // flux, because it reads `flow.phi` and this is it.
                Some(mw) => &mw.phi_m,
            },
            nu: self.coeffs.alpha_laminar(flow.nu),
        };

        let alpha = self.core.ctrl.k_relax;
        let sc: SolverControls = self.core.ctrl.k_solver;
        let mut perf = SolverPerformance::default();

        // `nNonOrthogonalCorrectors` EXTRA passes, each reassembling against
        // the field the last produced so the explicit corrections - the
        // non-orthogonal one of SPEC-LIT §3.2 and the deferred one of §11.1 -
        // are evaluated at a fresher solution (Jasak §3.4.3). Zero means one
        // pass. This loop used to run for the pressure equation alone, so a
        // case asking for two correctors got them in `p` and nowhere else.
        for _pass in 0..=self.core.ctrl.n_non_orth_correctors {
            match (&self.mass, rho) {
                (None, _) => self.core.assemble_transport(
                    gpu,
                    &thermal,
                    &self.psi,
                    self.conv,
                    self.coeffs.r_prt(),
                )?,
                (Some(mw), Some(rho)) => {
                    let mass = crate::turbulence::MassWeighting {
                        rho: &rho.f,
                        rho0: &rho.f0,
                        rho00: &rho.f00,
                        rho_face: &mw.rho_face,
                        cont_ddt: &mw.cont_ddt,
                    };
                    match &self.lam {
                        None => self.core.assemble_transport_mass_weighted(
                            gpu,
                            &thermal,
                            &self.psi,
                            self.conv,
                            self.coeffs.r_prt(),
                            &mass,
                        )?,
                        // SPEC-LIT §133.17: the laminar half from the field.
                        Some(lam) => self.core.assemble_transport_mass_weighted_lam(
                            gpu,
                            &thermal,
                            &self.psi,
                            self.conv,
                            self.coeffs.r_prt(),
                            &mass,
                            &lam.field,
                            &lam.k,
                        )?,
                    }
                }
                (Some(_), None) => unreachable!(
                    "correct_with_density refuses the mass-weighted/no-rho pair \
                     before this body runs"
                ),
            }

            // The volumetric sources of SPEC-LIT 18: heat release, a
            // reaction rate, a fixed-value constraint. Applied here, between
            // the equation's own terms and the relaxation, because that is
            // where fvm_su/fvm_sp put every other source in the solver - a
            // term added after relaxation would be the only one not relaxed.
            //
            // `psi.f` is the current field, which the mixed linearisation of
            // SPEC-LIT 3.4 evaluates its explicit half at. No velocity is
            // passed: a porous drag is a momentum source and has no meaning
            // on a scalar, and `SourceSet::apply` refuses it by name rather
            // than ignoring it.
            if !self.sources.is_empty() {
                let ScalarTransport { sources, srck, core, psi, .. } = self;
                sources.apply(gpu, srck, &mut core.a, &m.v, Some(&psi.f), None)?;
                sources.flag_constraints(gpu, srck, &mut core.a)?;
            }

            // The caller's own per-cell source, in the same place and with
            // the same sign convention every other source in this solver
            // uses.
            if let Some(su) = su {
                let crate::turbulence::RasCore { fv, a, .. } = &mut self.core;
                crate::fv::fvm_su(gpu, fv, a, m, su, 1.0)?;
            }

            // SPEC-LIT 139.5: the solve through the part's SPMD Krylov when
            // a route is set, the rank-local `solver::solve` otherwise.
            perf = self.core.solve_equation_route(
                gpu,
                &mut self.psi,
                alpha,
                &sc,
                false,
                self.sources.has_constraints(),
                self.route.as_deref_mut(),
            )?;

            // SPEC-LIT 139.5: the halo, then the boundary evaluation - or,
            // serially, exactly the `correct_boundary_conditions` call this
            // struct always made.
            match self.exchange.as_deref_mut() {
                Some(x) => x.field(gpu, &self.core.fld, &mut self.psi, m)?,
                None => {
                    field_ops::correct_boundary_conditions(gpu, &self.core.fld, &mut self.psi, m)?
                }
            }
        }

        Ok(perf)
    }
}

// ==========================================================================
//  The decomposed seams - SPEC-LIT 139.5 (PAR-11)
// ==========================================================================

impl<'m> ScalarTransport<'m> {
    /// SPEC-LIT 139.5 (PAR-11): this equation's solve through a part's SPMD
    /// Krylov; `None` = [`crate::solver::solve`] as today.
    pub fn set_route(&mut self, route: Option<Box<dyn crate::momentum::ComponentRoute + 'm>>) {
        self.route = route;
    }

    /// SPEC-LIT 139.5: this field's halo + boundary evaluation on a part.
    /// Refusals ([`Error::Config`], message starts `distflow: `), checked
    /// only when `x` is `Some`: a convection scheme that needs a far-cell
    /// gradient, a snGrad / corrector count that needs one too, and the
    /// mass weighting - the halo of `rho` has no exchange yet.
    pub fn set_exchange(
        &mut self,
        x: Option<Box<dyn crate::distflow::FlowExchange + 'm>>,
    ) -> Result<()> {
        if let Some(_) = &x {
            match self.conv.scheme {
                crate::fv::DivScheme::Upwind | crate::fv::DivScheme::Central => {}
                other => {
                    return Err(Error::Config(format!(
                        "distflow: divScheme {other:?} needs a cell gradient \
                         at the far cell of a face, and gradients have no \
                         halo on the scalar path yet (PAR-11); a decomposed \
                         ScalarTransport runs upwind or central convection only"
                    )));
                }
            }
            if self.core.ctrl.sn_grad != crate::fv::SnGradScheme::Uncorrected
                || self.core.ctrl.n_non_orth_correctors > 0
            {
                return Err(Error::Config(format!(
                    "distflow: snGrad {:?} with {} non-orthogonal corrector(s) \
                     adds the correction at the far cell of a face; a \
                     decomposed ScalarTransport runs snGrad uncorrected and \
                     zero correctors only",
                    self.core.ctrl.sn_grad, self.core.ctrl.n_non_orth_correctors
                )));
            }
            if self.mass.is_some() {
                return Err(Error::Config(
                    "distflow: a decomposed ScalarTransport cannot run the \
                     mass-weighted equation - rho's halo has no exchange yet \
                     (PAR-11)"
                        .to_string(),
                ));
            }
            if matches!(
                self.core.ddt.scheme,
                crate::timescheme::DdtScheme::CrankNicolson(_)
            ) {
                return Err(Error::Config(
                    "distflow: a decomposed ScalarTransport cannot run \
                     `CrankNicolson` - the explicit half of the theta \
                     weighting reads psi^{n-1} at processor faces, whose halo \
                     is not exchanged (SPEC-LIT 13.1). Alternative: `Euler` \
                     or `backward`."
                        .to_string(),
                ));
            }
        }
        self.exchange = x;
        Ok(())
    }

    /// True when a decomposed run's exchange is set.
    pub fn has_exchange(&self) -> bool {
        self.exchange.is_some()
    }
}

// ==========================================================================
//  Tests
// ==========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    // f32 (F32-17): the diffusivities are ~3.6e-3, below R's 0.01 band
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn the_effective_diffusivity_is_the_two_prandtl_numbers() {
        let c = ScalarTransportCoeffs { pr: 0.71, prt: 0.85 };
        let nu = 1.5e-5;

        // What RasCore will build: nu' + r_sigma*nut.
        let nut = 3.0e-3;
        let alpha_eff = c.alpha_laminar(nu) + c.r_prt() * nut;

        let want = nu / 0.71 + nut / 0.85;
        assert!((alpha_eff - want).abs() < 1e-18);
    }

    #[test]
    fn a_non_positive_prandtl_number_is_refused() {
        assert!(ScalarTransportCoeffs { pr: 0.0, prt: 0.85 }.validate().is_err());
        assert!(ScalarTransportCoeffs { pr: 0.71, prt: -1.0 }.validate().is_err());
        assert!(ScalarTransportCoeffs::default().validate().is_ok());
    }

    #[test]
    fn the_weighted_mean_is_weighted() {
        // Two cells, one ten times the volume of the other. The mean must sit
        // near the big cell's value, not half way.
        let s = weighted_stats(&[300.0, 1200.0], &[10.0, 1.0]).expect("stats");
        assert_eq!(s.min, 300.0);
        assert_eq!(s.max, 1200.0);

        let want = (10.0 * 300.0 + 1.0 * 1200.0) / 11.0;
        assert!((s.mean - want).abs() < 1e-10, "{} vs {want}", s.mean);
        assert!(s.mean < 400.0, "volume weighting was not applied");
    }

    #[test]
    fn stats_refuse_a_mismatched_or_empty_input() {
        assert!(weighted_stats(&[1.0, 2.0], &[1.0]).is_err());
        assert!(weighted_stats(&[], &[]).is_err());
        assert!(weighted_stats(&[1.0], &[-1.0]).is_err());
    }

    // ----------------------------------------------------------------------
    //  On a device: the effective diffusivity, measured
    // ----------------------------------------------------------------------

    fn gpu() -> Option<crate::Gpu> {
        crate::Gpu::new(0).ok()
    }

    /// One-dimensional conduction: `N` cells along `x`, Dirichlet `T = 0` at
    /// both ends, and nothing at all across `y` and `z`.
    fn slab(n: usize, h: Scalar) -> HostMesh {
        use crate::mesh::PatchKind;

        let (mut m, points, faces) =
            crate::mesh::topology::tests::box_mesh([n, 1, 1], crate::Vec3::new(h, h, h));

        // x: the two ends. Everything else contributes nothing, which is what
        // makes this a one-dimensional problem rather than a thin box.
        let kinds = [
            PatchKind::Generic,
            PatchKind::Generic,
            PatchKind::Empty,
            PatchKind::Empty,
            PatchKind::Empty,
            PatchKind::Empty,
        ];
        for (p, k) in m.patches.iter_mut().zip(kinds) {
            p.kind = k;
            p.type_name = if k == PatchKind::Empty { "empty" } else { "patch" }.to_string();
        }

        m.compute_geometry(&points, &faces).expect("slab geometry");
        m.build_cell_face_maps();
        m
    }

    /// Transient conduction in a slab, against the exact decay rate of the
    /// DISCRETE operator.
    ///
    /// A cell-centred sine is an exact eigenvector of the finite-volume
    /// laplacian on a uniform mesh with Dirichlet faces. Writing
    /// `theta = pi·h/L` and `x_i = (i + 1/2)h`,
    ///
    /// ```text
    /// T_i = sin(pi x_i / L)   =>   laplacian(T)_i / V = kappa·T_i ,
    /// kappa = (2 cos(theta) - 2)/h²
    /// ```
    ///
    /// - the interior rows give `2cos(theta) - 2` immediately, and the two
    /// boundary rows give the same because `sin(3θ/2) = (2cos θ + 1)sin(θ/2)`.
    /// One Euler implicit step therefore multiplies the whole field by exactly
    /// `1/(1 + alpha_eff·kappa·dt)`, and after `n` steps by that to the `n`.
    ///
    /// That factor is the only place `alpha_eff` appears, so the test measures
    /// the effective diffusivity itself: swap `Pr` for `Pr_t`, invert either,
    /// or drop one of the two terms and the decay comes out wrong by tens of
    /// per cent while the profile still looks perfectly reasonable.
    #[test]
    fn a_slab_cools_at_the_rate_the_effective_diffusivity_says() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        const N: usize = 20;
        let h: Scalar = 0.05;
        let l = N as Scalar * h;

        let hm = slab(N, h);
        let m = crate::GpuMesh::upload(&g, &hm)?;

        let nu: Scalar = 1.0e-3;
        let nut_value: Scalar = 3.0e-3;
        let coeffs = ScalarTransportCoeffs { pr: 0.71, prt: 0.85 };
        let alpha_eff = nu / coeffs.pr + nut_value / coeffs.prt;

        let dt: Scalar = 0.5;
        let steps = 10;

        let ctrl = TurbulenceControls {
            k_solver: SolverControls {
                tolerance: 1e-14,
                rel_tol: 0.0,
                max_iter: 500,
                check_interval: 1,
                ..SolverControls::default()
            },
            // No relaxation: this is a transient, and an under-relaxed
            // transient measures the relaxation factor rather than the
            // diffusivity.
            k_relax: 1.0,
            steady: false,
            delta_t: dt,
            sn_grad: crate::fv::SnGradScheme::Uncorrected,
            ..TurbulenceControls::default()
        };

        let mut st = ScalarTransport::new(&g, &hm, &m, "T", coeffs, ctrl)?;

        // T = sin(pi x / L), zero at both ends.
        let x = |i: usize| (i as Scalar + 0.5) * h;
        let t0: Vec<Scalar> = (0..N)
            .map(|i| (std::f64::consts::PI * f64::from(x(i)) / f64::from(l)).sin() as Scalar)
            .collect();

        {
            let f = st.field_mut();
            g.write(&mut f.f, &t0)?;

            let nbf = hm.n_boundary_faces;
            let mut kind = vec![crate::field::BcKind::Empty as crate::Label; nbf];
            let mut fr = vec![0.0 as Scalar; nbf];
            for (p, pi) in hm.patches.iter().enumerate() {
                if p < 2 {
                    for k in 0..pi.size {
                        kind[pi.start + k] = crate::field::BcKind::FixedValue as crate::Label;
                        fr[pi.start + k] = 1.0;
                    }
                }
            }
            g.write(&mut f.bc_kind, &kind)?;
            g.write(&mut f.fr, &fr)?;
        }
        st.initialise(&g)?;

        // A uniform, non-zero eddy viscosity, boundary faces included: the
        // wall diffusivity is what `face_diffusivity` reads there.
        let mut nut = crate::field::GpuScalarField::zeros(&g, &m, "nut")?;
        g.write(&mut nut.f, &vec![nut_value; hm.n_cells])?;
        g.write(&mut nut.bf, &vec![nut_value; hm.n_boundary_faces])?;
        g.write(
            &mut nut.bc_kind,
            &vec![crate::field::BcKind::Calculated as crate::Label; hm.n_boundary_faces],
        )?;

        // Still fluid: no convection, so the decay is diffusion and nothing
        // else.
        let u = crate::field::GpuVectorField::zeros(&g, &m, "U")?;
        let phi = crate::field::GpuSurfaceScalarField::zeros(&g, &m, "phi")?;
        let flow = FlowState::new(&u, &phi, nu);

        for _ in 0..steps {
            st.correct(&g, &flow, &nut)?;
        }

        let got = g.download(&st.field().f)?;

        let theta = std::f64::consts::PI * f64::from(h) / f64::from(l);
        let kappa = (2.0 - 2.0 * theta.cos()) / f64::from(h * h);
        let per_step = 1.0 / (1.0 + f64::from(alpha_eff) * kappa * f64::from(dt));
        let decay = per_step.powi(steps);

        assert!(
            decay < 0.9 && decay > 0.1,
            "the test decays by {decay}, which measures nothing"
        );

        for i in 0..N {
            let want = decay as Scalar * t0[i];
            assert!(
                (((got[i] - want).abs()) as f64) < crate::precision::roundoff_tol(1e-9) * (1.0 + want.abs()) as f64,
                "cell {i}: T = {}, the discrete decay rate says {want}",
                got[i]
            );
        }

        // A control: the same field with the two Prandtl numbers swapped
        // decays measurably differently, so the assertion above really is
        // sensitive to which is which.
        let swapped = nu / coeffs.prt + nut_value / coeffs.pr;
        let other = (1.0 / (1.0 + f64::from(swapped) * kappa * f64::from(dt))).powi(steps);
        assert!(
            (other - decay).abs() > 1.0e6 * 1.0e-9,
            "swapping Pr and Prt would change the decay factor by only {},              which is not enough for the assertion above to be a real test",
            (other - decay).abs()
        );

        Ok(())
    }

    /// A scalar equal to its own inlet value is carried unchanged.
    ///
    /// The convection operator's rows sum to zero when the flux is
    /// conservative (SPEC-LIT §3.1), so a uniform field is in its null space
    /// and a uniform inlet condition must reproduce itself exactly - no
    /// numerical diffusion, no overshoot, no drift over any number of steps.
    /// It is the cheapest statement that the convection and diffusion
    /// coefficients and their diagonals were assembled consistently.
    #[test]
    // f32 (F32-17): one ULP at T=350 is 3e-5, past the 1e-5 cap
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn a_uniform_scalar_is_carried_unchanged() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        const N: usize = 12;
        let h: Scalar = 0.1;
        let hm = slab(N, h);
        let m = crate::GpuMesh::upload(&g, &hm)?;

        let value: Scalar = 350.0;
        let nu: Scalar = 1.0e-5;

        let ctrl = TurbulenceControls {
            k_solver: SolverControls {
                tolerance: 1e-14,
                max_iter: 500,
                check_interval: 1,
                ..SolverControls::default()
            },
            k_relax: 1.0,
            steady: false,
            delta_t: 0.1,
            sn_grad: crate::fv::SnGradScheme::Uncorrected,
            ..TurbulenceControls::default()
        };

        let mut st = ScalarTransport::new(&g, &hm, &m, "T", ScalarTransportCoeffs::default(), ctrl)?;

        {
            let f = st.field_mut();
            g.write(&mut f.f, &vec![value; hm.n_cells])?;

            let nbf = hm.n_boundary_faces;
            let mut kind = vec![crate::field::BcKind::Empty as crate::Label; nbf];
            let mut fr = vec![0.0 as Scalar; nbf];
            let mut rv = vec![0.0 as Scalar; nbf];
            for (p, pi) in hm.patches.iter().enumerate() {
                for k in 0..pi.size {
                    match p {
                        // xmin: the inlet, held at the same value.
                        0 => {
                            kind[pi.start + k] = crate::field::BcKind::FixedValue as crate::Label;
                            fr[pi.start + k] = 1.0;
                            rv[pi.start + k] = value;
                        }
                        // xmax: the outlet, zero gradient.
                        1 => {
                            kind[pi.start + k] = crate::field::BcKind::ZeroGradient as crate::Label
                        }
                        _ => {}
                    }
                }
            }
            g.write(&mut f.bc_kind, &kind)?;
            g.write(&mut f.fr, &fr)?;
            g.write(&mut f.ref_value, &rv)?;
        }
        st.initialise(&g)?;

        let nut = crate::field::GpuScalarField::zeros(&g, &m, "nut")?;

        // A uniform flux of 1 m/s through the x faces, exactly conservative.
        let u = crate::field::GpuVectorField::zeros(&g, &m, "U")?;
        let mut phi = crate::field::GpuSurfaceScalarField::zeros(&g, &m, "phi")?;
        let area = h * h;
        g.write(&mut phi.f, &vec![area; hm.n_internal_faces])?;
        {
            let mut bphi = vec![0.0 as Scalar; hm.n_boundary_faces];
            for (p, pi) in hm.patches.iter().enumerate() {
                let s = match p {
                    0 => -area,
                    1 => area,
                    _ => 0.0,
                };
                for k in 0..pi.size {
                    bphi[pi.start + k] = s;
                }
            }
            g.write(&mut phi.bf, &bphi)?;
        }
        let flow = FlowState::new(&u, &phi, nu);

        for _ in 0..20 {
            st.correct(&g, &flow, &nut)?;
        }

        let got = g.download(&st.field().f)?;
        for (i, v) in got.iter().enumerate() {
            assert!(
                (v - value).abs() < 1e-10,
                "cell {i} drifted to {v} from a uniform {value}"
            );
        }
        Ok(())
    }

    #[test]
    fn a_uniform_field_has_a_uniform_mean() {
        let v = vec![293.15 as Scalar; 17];
        let w: Vec<Scalar> = (1..=17).map(|i| i as Scalar).collect();
        let s = weighted_stats(&v, &w).expect("stats");
        assert_eq!(s.min, 293.15);
        assert_eq!(s.max, 293.15);
        assert!((s.mean - 293.15).abs() < 1e-12);
    }
    // ----------------------------------------------------------------------
    //  SPEC-LIT §86: the species equation in `rho Y`
    // ----------------------------------------------------------------------

    /// A three-dimensional box whose six patches are all ordinary patches -
    /// no `empty`, so every face of every cell carries a flux and the
    /// continuity residual of §86.4 has somewhere to live.
    fn box3(n: usize, h: Scalar) -> HostMesh {
        use crate::mesh::PatchKind;

        let (mut m, points, faces) =
            crate::mesh::topology::tests::box_mesh([n, n, n], crate::Vec3::new(h, h, h));
        for p in m.patches.iter_mut() {
            p.kind = PatchKind::Generic;
            p.type_name = "patch".to_string();
        }
        m.compute_geometry(&points, &faces).expect("box geometry");
        m.build_cell_face_maps();
        m
    }

    fn mass_controls(dt: Scalar) -> TurbulenceControls {
        TurbulenceControls {
            k_solver: SolverControls {
                tolerance: 1e-14,
                rel_tol: 0.0,
                max_iter: 200,
                check_interval: 1,
                ..SolverControls::default()
            },
            k_relax: 1.0,
            steady: false,
            delta_t: dt,
            sn_grad: crate::fv::SnGradScheme::Uncorrected,
            ..TurbulenceControls::default()
        }
    }

    /// A density that varies cell to cell and level to level - the thing a
    /// constant-density equation gets wrong and this one has to carry.
    fn seeded_density(
        g: &crate::Gpu,
        m: &crate::GpuMesh,
        hm: &HostMesh,
    ) -> Result<GpuScalarField> {
        let mut rho = GpuScalarField::zeros(g, m, "rho")?;
        let f = |i: usize, k: Scalar| 1.2 + 0.31 * ((i as Scalar) * 0.37 + k).sin();
        let n = hm.n_cells;
        g.write(&mut rho.f, &(0..n).map(|i| f(i, 0.0)).collect::<Vec<_>>())?;
        g.write(&mut rho.f0, &(0..n).map(|i| f(i, 1.1)).collect::<Vec<_>>())?;
        g.write(&mut rho.f00, &(0..n).map(|i| f(i, 2.3)).collect::<Vec<_>>())?;
        g.write(
            &mut rho.bf,
            &(0..hm.n_boundary_faces).map(|i| f(i, 0.6)).collect::<Vec<_>>(),
        )?;
        g.write(
            &mut rho.bc_kind,
            &vec![crate::field::BcKind::Calculated as crate::Label; hm.n_boundary_faces],
        )?;
        Ok(rho)
    }

    /// A flux that is deliberately NOT solenoidal, so `sum_f (±phi_f)_P` is
    /// nonzero in every cell and the two legs of §86.4 have something to
    /// differ by.
    fn non_solenoidal_flux(
        g: &crate::Gpu,
        m: &crate::GpuMesh,
        hm: &HostMesh,
    ) -> Result<crate::field::GpuSurfaceScalarField> {
        let mut phi = crate::field::GpuSurfaceScalarField::zeros(g, m, "phi")?;
        g.write(
            &mut phi.f,
            &(0..hm.n_internal_faces)
                .map(|i| 1e-3 * (0.7 + ((i as Scalar) * 0.19).sin()))
                .collect::<Vec<_>>(),
        )?;
        g.write(
            &mut phi.bf,
            &(0..hm.n_boundary_faces)
                .map(|i| 1e-3 * (0.4 + ((i as Scalar) * 0.11).cos()))
                .collect::<Vec<_>>(),
        )?;
        Ok(phi)
    }

    /// **SPEC-LIT §86.5 row 1.** (86.4)'s continuity coefficient is exactly
    /// what the `rho`-weighted `ddt` puts into a row whose field is 1.
    ///
    /// `fvm_ddt_rho` writes `diag += V a_N rho` and
    /// `source -= V (a_0 rho0 psi0 + a_00 rho00 psi00)`, so with
    /// `psi0 = psi00 = 1` the row's value at `psi = 1` is `diag - source`,
    /// and that must be `V` times what `Ddt::rho_continuity` produced. If the
    /// two ever disagreed, `bounded` would subtract a different term from the
    /// one the `ddt` put in and §86.4's whole construction would be false.
    #[test]
    fn the_continuity_coefficient_is_the_rho_weighted_ddt_of_a_uniform_field() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        let h: Scalar = 0.02;
        let hm = box3(4, h);
        let m = crate::GpuMesh::upload(&g, &hm)?;
        let n = hm.n_cells;

        for scheme in [crate::timescheme::DdtScheme::Euler, crate::timescheme::DdtScheme::Backward] {
            let mut ddt = crate::timescheme::Ddt::new(
                &g,
                &m,
                scheme,
                0.004,
                crate::timescheme::LtsControls::default(),
            )?;
            // Two steps closed, so `backward` is on its own two-level
            // coefficients rather than the first-step Euler fallback.
            ddt.advance(0.004);
            ddt.advance(0.004);

            let rho = seeded_density(&g, &m, &hm)?;
            let mut cont: crate::device::DevBuf<Scalar> = g.zeros(n)?;
            ddt.rho_continuity(&g, &mut cont, &m, &rho.f, &rho.f0, &rho.f00)?;

            let ones = vec![1.0 as Scalar; n];
            let mut psi = GpuScalarField::zeros(&g, &m, "psi")?;
            g.write(&mut psi.f0, &ones)?;
            g.write(&mut psi.f00, &ones)?;

            let mut a = crate::ldu::GpuLduMatrix::new(&g, &m)?;
            a.zero(&g)?;
            ddt.add_rho(&g, &mut a, &m, &rho.f, &rho.f0, &rho.f00, &psi.f0, &psi.f00, 1.0)?;

            let diag = g.download(&a.diag)?;
            let src = g.download(&a.source)?;
            let c = g.download(&cont)?;

            let mut worst = 0.0f64;
            let mut scale = 0.0f64;
            for i in 0..n {
                let row = f64::from(diag[i]) - f64::from(src[i]);
                let want = f64::from(hm.v[i]) * f64::from(c[i]);
                worst = worst.max((row - want).abs());
                scale = scale.max(want.abs());
            }
            assert!(scale > 0.0, "{scheme:?}: the test built a zero ddt, which measures nothing");
            assert!(
                worst <= 1e-6 * scale,
                "{scheme:?}: rho_continuity and fvm_ddt_rho disagree by {worst:e} \
                 against a scale of {scale:e}"
            );
        }
        Ok(())
    }

    /// **SPEC-LIT §86.5 row 2.** On a mass-weighted equation the difference
    /// between the `bounded` and the conservative assembly is EXACTLY
    /// `psi_P` times the discrete continuity residual
    ///
    /// ```text
    /// R_P = V_P (a_N rho + a_0 rho^0 + a_00 rho^00)_P + sum_f (±phi_m,f)_P
    /// ```
    ///
    /// - both halves of it, not just the flux half §3.1 knows about. Both
    /// corrections write to the DIAGONAL and nowhere else, so the difference
    /// of the two diagonals is the whole of it and this compares them
    /// directly.
    ///
    /// This is the identity §86.4 rests on: it is why the conservative leg
    /// closes the budget by construction, why the bounded leg misses it by
    /// `sum_c Y_P R_P` and by nothing else, and why the run can print that
    /// number.
    #[test]
    fn the_bounded_correction_is_the_whole_continuity_residual() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        let h: Scalar = 0.02;
        let hm = box3(4, h);
        let m = crate::GpuMesh::upload(&g, &hm)?;
        let n = hm.n_cells;

        let dt: Scalar = 0.004;
        let coeffs = ScalarTransportCoeffs { pr: 0.71, prt: 0.7 };
        let mut st = ScalarTransport::new(&g, &hm, &m, "Y_A", coeffs, mass_controls(dt))?;
        st.use_mass_weighting(&g)?;

        let rho = seeded_density(&g, &m, &hm)?;
        let phi = non_solenoidal_flux(&g, &m, &hm)?;
        let u = crate::field::GpuVectorField::zeros(&g, &m, "U")?;
        let nut = crate::field::GpuScalarField::zeros(&g, &m, "nut")?;
        let flow = FlowState::new(&u, &phi, 1.5e-5);

        g.write(&mut st.field_mut().f, &(0..n).map(|i| 0.2 + 0.001 * i as Scalar).collect::<Vec<_>>())?;
        st.initialise(&g)?;
        // One correct, only to fill the mass state - `rho_face`, `phi_m` and
        // (86.4)'s coefficient - with the same arithmetic the solver uses.
        st.correct_with_density(&g, &flow, &nut, None, Some(&rho))?;

        let mut diag = [Vec::new(), Vec::new()];
        for (slot, bounded) in [false, true].into_iter().enumerate() {
            let ScalarTransport { core, mass, psi, conv, coeffs, .. } = &mut st;
            let mw = mass.as_ref().expect("mass weighted");
            let thermal = FlowState { u: flow.u, phi: &mw.phi_m, nu: coeffs.alpha_laminar(flow.nu) };
            let weighting = crate::turbulence::MassWeighting {
                rho: &rho.f,
                rho0: &rho.f0,
                rho00: &rho.f00,
                rho_face: &mw.rho_face,
                cont_ddt: &mw.cont_ddt,
            };
            core.assemble_transport_mass_weighted(
                &g,
                &thermal,
                psi,
                crate::io::schemes::DivEntry { bounded, ..*conv },
                coeffs.r_prt(),
                &weighting,
            )?;
            diag[slot] = g.download(&core.a.diag)?;
        }

        // R_P, host-side, from the same two arrays the assembly read.
        let mw = st.mass.as_ref().expect("mass weighted");
        let cont = g.download(&mw.cont_ddt)?;
        let pm_i = g.download(&mw.phi_m.f)?;
        let pm_b = g.download(&mw.phi_m.bf)?;
        let mut r = vec![0.0f64; n];
        for i in 0..n {
            r[i] = f64::from(hm.v[i]) * f64::from(cont[i]);
        }
        for f in 0..hm.n_internal_faces {
            let x = f64::from(pm_i[f]);
            r[hm.owner[f] as usize] += x;
            r[hm.neighbour[f] as usize] -= x;
        }
        for b in 0..hm.n_boundary_faces {
            r[hm.b_face_cells[b] as usize] += f64::from(pm_b[b]);
        }

        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        let mut saw_ddt_half = false;
        for i in 0..n {
            let got = f64::from(diag[1][i]) - f64::from(diag[0][i]);
            worst = worst.max((got + r[i]).abs());
            scale = scale.max(r[i].abs());
            // The flux half alone would leave `V*cont` unaccounted; check the
            // test actually has a ddt half worth catching.
            saw_ddt_half |= (f64::from(hm.v[i]) * f64::from(cont[i])).abs() > 1e-3 * scale.max(1e-30);
        }
        assert!(scale > 0.0, "the test built a zero residual, which measures nothing");
        assert!(saw_ddt_half, "the density does not vary in time here, so §86.4's new half is untested");
        assert!(
            worst <= 1e-5 * scale,
            "bounded - conservative is not the continuity residual: off by {worst:e} \
             against a scale of {scale:e}"
        );
        Ok(())
    }

    /// **SPEC-LIT §86.5 row 3, and (86.5) measured.** On a CLOSED domain the
    /// mass-weighted
    /// conservative equation holds `sum_c rho_P Y_P V_P` fixed - to the
    /// linear solver's own tolerance and not to anything about the flow -
    /// while the constant-density equation holds `sum_c Y_P V_P` fixed
    /// instead and lets the mass drift.
    ///
    /// This is the construction proof of §86.2. The flux here is deliberately
    /// NOT solenoidal and the density varies in space and in time, so every
    /// term (86.4) can produce is present and large: the identity holds
    /// anyway, because it comes from the convection telescoping and from the
    /// `ddt` term being `d(resident)/dt` written out, and neither of those
    /// asks anything of `phi` or of `rho`.
    ///
    /// The second half is what makes the first half mean something. §86.1's
    /// `-17 %` is exactly this drift: an equation that conserves `sum Y V`
    /// measured by a budget that meters `sum rho Y V`, on a flow whose `rho`
    /// runs from 1.2 to 0.22.
    #[test]
    fn the_conservative_mass_weighted_equation_holds_the_species_mass_fixed() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        let h: Scalar = 0.02;
        let hm = box3(4, h);
        let m = crate::GpuMesh::upload(&g, &hm)?;
        let n = hm.n_cells;
        let dt: Scalar = 0.004;

        // No diffusion at all: `D = 0` makes the laminar half `nu/Scalar::MAX`
        // and `nu_t` is left at zero, so the laplacian cannot move mass across
        // the closed boundary and the test measures the two terms it is about.
        // `Pr = Scalar::MAX` is what `SpeciesCoeffs::as_transport` builds for
        // `D = 0` - pure turbulent mixing, expressed as the largest finite
        // Prandtl number rather than as an infinity.
        let coeffs = ScalarTransportCoeffs { pr: Scalar::MAX, prt: 0.7 };

        // A CLOSED domain: every boundary face carries zero flux, so the
        // convection telescopes to nothing at all and the domain integral is
        // conserved exactly rather than up to an efflux that would have to be
        // metered with the scheme's own boundary weights.
        let mut phi = crate::field::GpuSurfaceScalarField::zeros(&g, &m, "phi")?;
        g.write(
            &mut phi.f,
            &(0..hm.n_internal_faces)
                .map(|i| 2e-4 * (0.8 + ((i as Scalar) * 0.29).sin()))
                .collect::<Vec<_>>(),
        )?;
        let u = crate::field::GpuVectorField::zeros(&g, &m, "U")?;
        let nut = crate::field::GpuScalarField::zeros(&g, &m, "nut")?;
        let flow = FlowState::new(&u, &phi, 1.5e-5);

        let y0: Vec<Scalar> =
            (0..n).map(|i| 0.3 + 0.2 * ((i as Scalar) * 0.41).sin()).collect();

        // The density: varying in space, and MOVING in time, so (86.4)'s ddt
        // half is nonzero throughout.
        let rho_at = |i: usize, step: usize| -> Scalar {
            1.2 + 0.3 * ((i as Scalar) * 0.37).sin() - 0.02 * step as Scalar
        };

        let mut mass = [Vec::new(), Vec::new()];
        for (slot, weighted) in [true, false].into_iter().enumerate() {
            let mut st = ScalarTransport::new(&g, &hm, &m, "Y_A", coeffs, mass_controls(dt))?;
            if weighted {
                st.use_mass_weighting(&g)?;
            }
            // The CONSERVATIVE scheme. (86.5) is about the leg with no
            // bounded correction, and `TurbulenceControls::default` carries
            // `bounded_convection` - the leg (86.6) is about instead.
            st.set_convection(crate::io::schemes::DivEntry {
                scheme: crate::fv::DivScheme::Upwind,
                bounded: false,
            });
            g.write(&mut st.field_mut().f, &y0)?;
            // Zero-gradient everywhere: with zero flux and zero diffusivity on
            // the boundary this makes the domain genuinely closed.
            g.write(
                &mut st.field_mut().bc_kind,
                &vec![crate::field::BcKind::ZeroGradient as crate::Label; hm.n_boundary_faces],
            )?;
            st.initialise(&g)?;

            let mut rho = GpuScalarField::zeros(&g, &m, "rho")?;
            g.write(
                &mut rho.bc_kind,
                &vec![crate::field::BcKind::Calculated as crate::Label; hm.n_boundary_faces],
            )?;

            for step in 0..6usize {
                // `rho` advances its own time levels beside the field, which
                // is what the driver's `gas.advance_time_levels()` does.
                let cur = g.download(&rho.f)?;
                g.write(&mut rho.f00, &g.download(&rho.f0)?)?;
                g.write(&mut rho.f0, &cur)?;
                let next: Vec<Scalar> = (0..n).map(|i| rho_at(i, step)).collect();
                g.write(&mut rho.f, &next)?;
                if step == 0 {
                    g.write(&mut rho.f0, &next)?;
                    g.write(&mut rho.f00, &next)?;
                }
                g.write(&mut rho.bf, &vec![1.2 as Scalar; hm.n_boundary_faces])?;

                if weighted {
                    st.correct_with_density(&g, &flow, &nut, None, Some(&rho))?;
                } else {
                    st.correct(&g, &flow, &nut)?;
                }

                let y = g.download(&st.field().f)?;
                let mut total = 0.0f64;
                for c in 0..n {
                    total += f64::from(next[c]) * f64::from(y[c]) * f64::from(hm.v[c]);
                }
                mass[slot].push(total);
            }
        }

        // The mass-weighted leg: `sum rho Y V` is fixed.
        let start = mass[0][0];
        assert!(start > 0.0, "the test starts from no mass at all");
        let mut worst = 0.0f64;
        for (k, &v) in mass[0].iter().enumerate() {
            let drift = (v - start).abs() / start;
            worst = worst.max(drift);
            assert!(
                drift < 3e-6,
                "step {k}: sum(rho Y V) moved by {drift:e} of itself - (86.5) says it cannot"
            );
        }

        // The constant-density leg, on the same flux and the same densities,
        // drifts by orders of magnitude more: it is conserving the OTHER
        // quantity.
        let start_v = mass[1][0];
        let drift_v = (mass[1][5] - start_v).abs() / start_v;
        assert!(
            drift_v > 1e3 * worst.max(1e-9),
            "the constant-density equation drifted by only {drift_v:e} against the \
             mass-weighted one's {worst:e}; this test is not distinguishing the two"
        );
        Ok(())
    }

    /// **SPEC-LIT §86.5 row 6.** The two modes and the two entry points are
    /// matched, and every mismatch is refused BY NAME rather than silently
    /// solving the equation that was not asked for.
    #[test]
    fn a_mismatched_density_and_mode_are_refused_by_name() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        let hm = box3(3, 0.02);
        let m = crate::GpuMesh::upload(&g, &hm)?;
        let coeffs = ScalarTransportCoeffs::default();
        let rho = seeded_density(&g, &m, &hm)?;
        let phi = non_solenoidal_flux(&g, &m, &hm)?;
        let u = crate::field::GpuVectorField::zeros(&g, &m, "U")?;
        let nut = crate::field::GpuScalarField::zeros(&g, &m, "nut")?;
        let flow = FlowState::new(&u, &phi, 1.5e-5);

        // Volumetric equation, handed a density.
        let mut st = ScalarTransport::new(&g, &hm, &m, "Y_A", coeffs, mass_controls(0.004))?;
        st.initialise(&g)?;
        let e = st
            .correct_with_density(&g, &flow, &nut, None, Some(&rho))
            .expect_err("a density on a constant-density equation must be refused");
        let msg = e.to_string();
        assert!(msg.contains("use_mass_weighting"), "the refusal must name the way out: {msg}");

        // Mass-weighted equation, corrected without one.
        let mut st = ScalarTransport::new(&g, &hm, &m, "Y_A", coeffs, mass_controls(0.004))?;
        st.use_mass_weighting(&g)?;
        st.initialise(&g)?;
        let e = st
            .correct_with_density(&g, &flow, &nut, None, None)
            .expect_err("a mass-weighted equation without a density must be refused");
        assert!(e.to_string().contains("§86"), "the refusal must cite the section: {e}");

        // ... and the constant-density entry point is refused outright.
        let e = st
            .correct(&g, &flow, &nut)
            .expect_err("the constant-density entry point must be refused");
        assert!(
            e.to_string().contains("correct_with_density"),
            "the refusal must name the entry point that works: {e}"
        );
        Ok(())
    }

    /// **SPEC-LIT §86.5 row 7, §86.7's table.** `localEuler` on a
    /// mass-weighted equation is
    /// refused by name, with the alternatives named.
    #[test]
    fn local_euler_is_refused_on_a_mass_weighted_equation() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        let hm = box3(3, 0.02);
        let m = crate::GpuMesh::upload(&g, &hm)?;
        let ddt = crate::timescheme::Ddt::new(
            &g,
            &m,
            crate::timescheme::DdtScheme::LocalEuler,
            0.004,
            crate::timescheme::LtsControls::default(),
        )?;
        let rho = seeded_density(&g, &m, &hm)?;
        let mut cont: crate::device::DevBuf<Scalar> = g.zeros(hm.n_cells)?;
        let e = ddt
            .rho_continuity(&g, &mut cont, &m, &rho.f, &rho.f0, &rho.f00)
            .expect_err("localEuler must be refused");
        let msg = e.to_string();
        assert!(msg.contains("localEuler"), "the refusal must name the scheme: {msg}");
        assert!(msg.contains("Euler"), "the refusal must name an alternative: {msg}");
        assert!(msg.contains("backward"), "the refusal must name every alternative: {msg}");
        assert!(msg.contains("steadyState"), "the refusal must name every alternative: {msg}");
        // SPEC-LIT §86.7 is the §13.4 refusal table this message implements -
        // NOT §86.3, which is the equation. §80 checks that a cited section
        // EXISTS and cannot check that it is the right one, so the citation is
        // pinned here instead.
        assert!(msg.contains("86.7"), "the refusal must cite its own contract: {msg}");
        // A `\`-continued Rust literal that loses its backslash still compiles
        // and still contains every substring above - it just renders with a run
        // of indentation in the middle of a sentence. That is how this message
        // reached a commit, so the shape is asserted and not only the words.
        assert!(
            !msg.contains("  "),
            "the refusal must not carry a broken line continuation: {msg}"
        );
        Ok(())
    }

    // ----------------------------------------------------------------------
    //  T20-TS-01: `backward` and `CrankNicolson` through the transport
    // ----------------------------------------------------------------------

    const SLAB_N: usize = 20;
    const SLAB_H: Scalar = 0.05;
    const SLAB_DT: Scalar = 0.5;
    const SLAB_NU: Scalar = 1.0e-3;
    const SLAB_NUT: Scalar = 3.0e-3;
    const SLAB_COEFFS: ScalarTransportCoeffs = ScalarTransportCoeffs { pr: 0.71, prt: 0.85 };

    /// The slab of `a_slab_cools_at_the_rate_the_effective_diffusivity_says`
    /// under the named `ddtSchemes` entry, NOT yet initialised (so a test may
    /// push a source first), with its seed `sin(pi x / L)`.
    fn slab_transport<'m>(
        g: &crate::Gpu,
        hm: &HostMesh,
        m: &'m crate::GpuMesh,
        ddt: crate::timescheme::DdtScheme,
    ) -> Result<(ScalarTransport<'m>, Vec<Scalar>)> {
        let l = SLAB_N as Scalar * SLAB_H;
        let ctrl = TurbulenceControls {
            k_solver: SolverControls {
                tolerance: 1e-14,
                rel_tol: 0.0,
                max_iter: 500,
                check_interval: 1,
                ..SolverControls::default()
            },
            k_relax: 1.0,
            steady: false,
            ddt,
            delta_t: SLAB_DT,
            sn_grad: crate::fv::SnGradScheme::Uncorrected,
            ..TurbulenceControls::default()
        };
        let mut st = ScalarTransport::new(g, hm, m, "T", SLAB_COEFFS, ctrl)?;
        let t0: Vec<Scalar> = (0..SLAB_N)
            .map(|i| {
                let x = (i as Scalar + 0.5) * SLAB_H;
                (std::f64::consts::PI * f64::from(x) / f64::from(l)).sin() as Scalar
            })
            .collect();
        let f = st.field_mut();
        g.write(&mut f.f, &t0)?;
        let nbf = hm.n_boundary_faces;
        let mut kind = vec![crate::field::BcKind::Empty as crate::Label; nbf];
        let mut fr = vec![0.0 as Scalar; nbf];
        for pi in hm.patches.iter().take(2) {
            for k in 0..pi.size {
                kind[pi.start + k] = crate::field::BcKind::FixedValue as crate::Label;
                fr[pi.start + k] = 1.0;
            }
        }
        g.write(&mut f.bc_kind, &kind)?;
        g.write(&mut f.fr, &fr)?;
        Ok((st, t0))
    }

    /// Still fluid with the uniform eddy viscosity of the Euler slab test,
    /// boundary faces included.
    struct StillSlab {
        nut: GpuScalarField,
        u: crate::field::GpuVectorField,
        phi: GpuSurfaceScalarField,
    }

    impl StillSlab {
        fn new(g: &crate::Gpu, m: &crate::GpuMesh, hm: &HostMesh) -> Result<Self> {
            let mut nut = GpuScalarField::zeros(g, m, "nut")?;
            g.write(&mut nut.f, &vec![SLAB_NUT; hm.n_cells])?;
            g.write(&mut nut.bf, &vec![SLAB_NUT; hm.n_boundary_faces])?;
            g.write(
                &mut nut.bc_kind,
                &vec![crate::field::BcKind::Calculated as crate::Label; hm.n_boundary_faces],
            )?;
            Ok(Self {
                nut,
                u: crate::field::GpuVectorField::zeros(g, m, "U")?,
                phi: GpuSurfaceScalarField::zeros(g, m, "phi")?,
            })
        }

        fn flow(&self) -> FlowState<'_> {
            FlowState::new(&self.u, &self.phi, SLAB_NU)
        }
    }

    /// `mu = alpha_eff kappa dt` of the discrete operator, exactly as the
    /// Euler slab test forms it.
    fn slab_mu() -> f64 {
        let alpha_eff = SLAB_NU / SLAB_COEFFS.pr + SLAB_NUT / SLAB_COEFFS.prt;
        let l = SLAB_N as Scalar * SLAB_H;
        let theta = std::f64::consts::PI * f64::from(SLAB_H) / f64::from(l);
        let kappa = (2.0 - 2.0 * theta.cos()) / f64::from(SLAB_H * SLAB_H);
        f64::from(alpha_eff) * kappa * f64::from(SLAB_DT)
    }

    /// Euler: `a_k = (1/(1+mu))^k`.
    fn slab_euler_decay(mu: f64, steps: usize) -> f64 {
        (1.0 / (1.0 + mu)).powi(steps as i32)
    }

    /// BDF2 with the Euler row on the first step (SPEC-LIT 105.16):
    /// `a_1 = a_0/(1+mu)`, `a_{k+1} = (2 a_k - a_{k-1}/2)/(3/2 + mu)`.
    fn slab_bdf2_decay(mu: f64, steps: usize) -> f64 {
        let (mut prev, mut cur) = (1.0, 1.0 / (1.0 + mu));
        for _ in 1..steps {
            (prev, cur) = (cur, (2.0 * cur - 0.5 * prev) / (1.5 + mu));
        }
        cur
    }

    /// Crank-Nicolson at theta 1/2: `((1 - mu/2)/(1 + mu/2))^k`.
    fn slab_cn_decay(mu: f64, steps: usize) -> f64 {
        ((1.0 - 0.5 * mu) / (1.0 + 0.5 * mu)).powi(steps as i32)
    }

    /// Every cell of `got` is `decay * t0` to the Euler test's tolerance.
    fn assert_slab_decay(got: &[Scalar], t0: &[Scalar], decay: f64, what: &str) {
        for i in 0..SLAB_N {
            let want = decay as Scalar * t0[i];
            assert!(
                (((got[i] - want).abs()) as f64)
                    < crate::precision::roundoff_tol(1e-9) * (1.0 + want.abs()) as f64,
                "{what}: cell {i}: T = {}, the discrete decay {decay} says {want}",
                got[i]
            );
        }
    }

    fn bits(v: &[Scalar]) -> Vec<u64> {
        v.iter().map(|&x| f64::from(x).to_bits()).collect()
    }

    /// **T20-TS-01.** `backward` through the transport is BDF2 with the
    /// tree's start-up (the Euler row on the first step, SPEC-LIT 105.16):
    /// `correct` opens its own time step, rotates `f00 <- f0 <- f` and
    /// advances the counter from the second call on. Before the fix every
    /// step took the step-0 Euler row, and the field decayed as Euler does.
    #[test]
    fn backward_is_bdf2_with_an_euler_first_step_on_the_slab() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let hm = slab(SLAB_N, SLAB_H);
        let m = crate::GpuMesh::upload(&g, &hm)?;
        let (mut st, t0) = slab_transport(&g, &hm, &m, crate::timescheme::DdtScheme::Backward)?;
        st.initialise(&g)?;
        let still = StillSlab::new(&g, &m, &hm)?;
        let flow = still.flow();
        for _ in 0..10 {
            st.correct(&g, &flow, &still.nut)?;
        }
        let mu = slab_mu();
        let (bdf2, euler) = (slab_bdf2_decay(mu, 10), slab_euler_decay(mu, 10));
        assert!(
            (bdf2 - euler).abs() > 1.0e6 * 1.0e-9,
            "BDF2 and Euler differ by only {}, which does not separate them",
            (bdf2 - euler).abs()
        );
        let got = g.download(&st.field().f)?;
        assert_slab_decay(&got, &t0, bdf2, "backward after 10 steps");
        Ok(())
    }

    /// **T20-TS-01.** `CrankNicolson 0.5` through the transport weights the
    /// operator by theta (SPEC-LIT 13.1): `((1 - mu/2)/(1 + mu/2))^k`, not
    /// the Euler decay it produced while `RasCore` never called
    /// `apply_theta`.
    #[test]
    fn crank_nicolson_weights_the_operator_by_theta_on_the_slab() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let hm = slab(SLAB_N, SLAB_H);
        let m = crate::GpuMesh::upload(&g, &hm)?;
        let cn = crate::timescheme::DdtScheme::CrankNicolson(0.5);
        let (mut st, t0) = slab_transport(&g, &hm, &m, cn)?;
        st.initialise(&g)?;
        let still = StillSlab::new(&g, &m, &hm)?;
        let flow = still.flow();
        for _ in 0..10 {
            st.correct(&g, &flow, &still.nut)?;
        }
        let mu = slab_mu();
        let (crank, euler) = (slab_cn_decay(mu, 10), slab_euler_decay(mu, 10));
        assert!(
            (crank - euler).abs() > 1.0e6 * 1.0e-9,
            "CN and Euler differ by only {}, which does not separate them",
            (crank - euler).abs()
        );
        let got = g.download(&st.field().f)?;
        assert_slab_decay(&got, &t0, crank, "CrankNicolson 0.5 after 10 steps");
        Ok(())
    }

    /// **T20-TS-01.** One `correct` is one time step: the counter reads 0
    /// during the first call and advances from the second on, `f00 <- f0 <-
    /// f` rotate bitwise under backward, `initialise` restarts the count
    /// (SPEC-LIT 105.17), and Euler never writes `f00`.
    #[test]
    fn one_correct_opens_one_time_step_and_initialise_restarts_the_count() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let hm = slab(SLAB_N, SLAB_H);
        let m = crate::GpuMesh::upload(&g, &hm)?;
        let still = StillSlab::new(&g, &m, &hm)?;
        let flow = still.flow();

        let (mut st, _) = slab_transport(&g, &hm, &m, crate::timescheme::DdtScheme::Backward)?;
        st.initialise(&g)?;
        let seeded = bits(&g.download(&st.field().f)?);
        assert_eq!(st.core.ddt.state.step, 0, "after initialise");
        st.correct(&g, &flow, &still.nut)?;
        assert_eq!(st.core.ddt.state.step, 0, "after correct #1");
        let after1 = bits(&g.download(&st.field().f)?);
        st.correct(&g, &flow, &still.nut)?;
        assert_eq!(st.core.ddt.state.step, 1, "after correct #2");
        assert_eq!(bits(&g.download(&st.field().f0)?), after1, "f0 after #2 is the field after #1");
        assert_eq!(bits(&g.download(&st.field().f00)?), seeded, "f00 after #2 is the seed");
        st.correct(&g, &flow, &still.nut)?;
        assert_eq!(st.core.ddt.state.step, 2, "after correct #3");

        st.initialise(&g)?;
        assert_eq!(st.core.ddt.state.step, 0, "after the second initialise");
        st.correct(&g, &flow, &still.nut)?;
        assert_eq!(st.core.ddt.state.step, 0, "after the first correct of the restart");

        let (mut eu, _) = slab_transport(&g, &hm, &m, crate::timescheme::DdtScheme::Euler)?;
        eu.initialise(&g)?;
        let f00 = bits(&g.download(&eu.field().f00)?);
        eu.correct(&g, &flow, &still.nut)?;
        eu.correct(&g, &flow, &still.nut)?;
        assert_eq!(bits(&g.download(&eu.field().f00)?), f00, "Euler wrote f00");
        Ok(())
    }

    /// **T20-TS-02 (T-ST).** `begin_time_step` opens this field's next time
    /// step for a caller that must read the opening levels first (SPEC-LIT
    /// 13.3): the counter, then `f00 <- f0 <- f`, handed to the next
    /// `correct`, which does not open another. A second begin before a
    /// correct is refused and changes nothing; a correct without a begin
    /// still opens its own step; `initialise` restarts the record.
    #[test]
    fn begin_time_step_hands_one_opening_to_the_next_correct() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let hm = slab(SLAB_N, SLAB_H);
        let m = crate::GpuMesh::upload(&g, &hm)?;
        let still = StillSlab::new(&g, &m, &hm)?;
        let flow = still.flow();
        let mu = slab_mu();
        if !cfg!(feature = "single") {
            for (got, want, what) in [
                (mu, 0.024317312362213381, "mu"),
                (slab_bdf2_decay(mu, 1), 0.97625998109303225, "decay after 1"),
                (slab_bdf2_decay(mu, 2), 0.95289868481196638, "decay after 2"),
                (slab_bdf2_decay(mu, 3), 0.93003429638969137, "decay after 3"),
            ] {
                assert!((got - want).abs() < 1e-12, "{what}: {got} against the supervisor's {want}");
            }
        }

        let (mut st, _) = slab_transport(&g, &hm, &m, crate::timescheme::DdtScheme::Backward)?;
        st.initialise(&g)?;
        let t0 = g.download(&st.field().f)?;
        // 1. correct #1 opens its own step.
        st.correct(&g, &flow, &still.nut)?;
        let t1 = g.download(&st.field().f)?;
        assert_slab_decay(&t1, &t0, slab_bdf2_decay(mu, 1), "after correct #1");
        // 2. the caller opens step 2.
        st.begin_time_step(&g)?;
        assert_eq!(st.core.ddt.state.step, 1, "after begin_time_step");
        assert_eq!(bits(&g.download(&st.field().f0)?), bits(&t1), "f0 after the begin is T1");
        assert_eq!(bits(&g.download(&st.field().f00)?), bits(&t0), "f00 after the begin is t0");
        // 3. a second begin is refused and changes nothing.
        let e = st.begin_time_step(&g).expect_err("a second begin must be refused").to_string();
        println!("{e}");
        assert!(e.contains("begin_time_step") && e.contains("correct") && e.contains("13.3"), "{e}");
        assert!(!e.contains("  "), "double space in: {e}");
        assert_eq!(st.core.ddt.state.step, 1, "the refusal moved the counter");
        assert_eq!(bits(&g.download(&st.field().f0)?), bits(&t1), "the refusal moved f0");
        assert_eq!(bits(&g.download(&st.field().f00)?), bits(&t0), "the refusal moved f00");
        // 4. correct #2 uses that opening.
        st.correct(&g, &flow, &still.nut)?;
        assert_eq!(st.core.ddt.state.step, 1, "after correct #2");
        assert_eq!(bits(&g.download(&st.field().f0)?), bits(&t1), "correct #2 rotated f0");
        assert_eq!(bits(&g.download(&st.field().f00)?), bits(&t0), "correct #2 rotated f00");
        assert_slab_decay(&g.download(&st.field().f)?, &t0, slab_bdf2_decay(mu, 2), "after correct #2");
        // 5. correct #3, with no begin, opens its own step.
        st.correct(&g, &flow, &still.nut)?;
        assert_eq!(st.core.ddt.state.step, 2, "after correct #3");
        assert_slab_decay(&g.download(&st.field().f)?, &t0, slab_bdf2_decay(mu, 3), "after correct #3");
        // 6. initialise restarts the record.
        st.initialise(&g)?;
        assert_eq!(st.core.ddt.state.step, 0, "after the second initialise");
        st.begin_time_step(&g)?;
        assert_eq!(st.core.ddt.state.step, 0, "the first begin after a restart");
        Ok(())
    }

    /// A `FlowExchange` that is never called: the refusal under test is made
    /// before any exchange is used.
    struct NeverCalled;

    #[rustfmt::skip]
    impl crate::distflow::FlowExchange for NeverCalled {
        fn field(&mut self, _: &crate::Gpu, _: &field_ops::FieldKernels, _: &mut GpuScalarField, _: &GpuMesh) -> Result<()> { unreachable!() }
        fn field_vector(&mut self, _: &crate::Gpu, _: &field_ops::FieldKernels, _: &mut crate::field::GpuVectorField, _: &GpuMesh) -> Result<()> { unreachable!() }
        fn cells(&mut self, _: &crate::Gpu, _: &mut DevBuf<Scalar>) -> Result<()> { unreachable!() }
        fn cells_vector(&mut self, _: &crate::Gpu, _: &mut DevBuf<crate::Vec3>) -> Result<()> { unreachable!() }
        fn cells_label(&mut self, _: &crate::Gpu, _: &mut DevBuf<crate::Label>) -> Result<()> { unreachable!() }
        fn max(&mut self, _: Scalar) -> Result<Scalar> { unreachable!() }
        fn any(&mut self, _: bool) -> Result<bool> { unreachable!() }
        fn owner_value(&mut self, _: Option<Scalar>) -> Result<Scalar> { unreachable!() }
        fn local_of_global(&self, _: usize) -> Option<usize> { unreachable!() }
        fn world_mean(&mut self, _: Scalar, _: usize) -> Result<Scalar> { unreachable!() }
        fn world_mean_exact(&mut self, _: &crate::Gpu, _: &DevBuf<Scalar>, _: usize, _: usize) -> Result<Scalar> { unreachable!() }
    }

    /// **T20-TS-01, SPEC-LIT 13.4.** `CrankNicolson` is refused by name where
    /// the theta weighting is not implemented: on the mass-weighted (86.3)
    /// ddt, in a solve whose relaxation factor would sit in theta's slot, and
    /// on a decomposed equation.
    #[test]
    fn crank_nicolson_refusals_name_the_setting() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        use crate::timescheme::{Ddt, DdtScheme, LtsControls};
        let cn = DdtScheme::CrankNicolson(0.5);

        // (a) The mass-weighted ddt: `rho_continuity` and `add_rho`.
        let hm3 = box3(3, 0.02);
        let m3 = crate::GpuMesh::upload(&g, &hm3)?;
        let ddt = Ddt::new_with_relax(&g, &m3, cn, 0.004, LtsControls::default(), false)?;
        let rho = seeded_density(&g, &m3, &hm3)?;
        let mut cont: DevBuf<Scalar> = g.zeros(hm3.n_cells)?;
        let psi = GpuScalarField::zeros(&g, &m3, "psi")?;
        let mut a = crate::ldu::GpuLduMatrix::new(&g, &m3)?;
        a.zero(&g)?;
        let refusals = [
            ddt.rho_continuity(&g, &mut cont, &m3, &rho.f, &rho.f0, &rho.f00),
            ddt.add_rho(&g, &mut a, &m3, &rho.f, &rho.f0, &rho.f00, &psi.f0, &psi.f00, 1.0),
        ];
        for r in refusals {
            let msg = r.expect_err("CrankNicolson on a mass-weighted equation must be refused").to_string();
            for word in ["CrankNicolson", "Euler", "backward", "steadyState", "86.7"] {
                assert!(msg.contains(word), "the refusal must contain {word}: {msg}");
            }
            assert!(!msg.contains("  "), "the refusal carries a broken line continuation: {msg}");
        }

        // (b) A relaxation factor other than 1 in a CrankNicolson solve.
        let hm = slab(SLAB_N, SLAB_H);
        let m = crate::GpuMesh::upload(&g, &hm)?;
        let (mut st, _) = slab_transport(&g, &hm, &m, cn)?;
        st.initialise(&g)?;
        let still = StillSlab::new(&g, &m, &hm)?;
        let flow = still.flow();
        let sc = st.core.ctrl.k_solver;
        st.core.assemble_transport(&g, &flow, &st.psi, st.conv, st.coeffs.r_prt())?;
        let msg = st
            .core
            .solve_equation_with(&g, &mut st.psi, 0.7, &sc, false, false)
            .expect_err("a relaxation factor of 0.7 under CrankNicolson must be refused")
            .to_string();
        assert!(msg.contains("CrankNicolson") && msg.contains("0.7"), "{msg}");

        // (c) A decomposed equation.
        let msg = st
            .set_exchange(Some(Box::new(NeverCalled)))
            .expect_err("a decomposed CrankNicolson transport must be refused")
            .to_string();
        assert!(msg.starts_with("distflow: ") && msg.contains("CrankNicolson"), "{msg}");
        Ok(())
    }

    /// **T20-TS-01.** The theta weighting is applied to the whole matrix, so
    /// a pinned row must be pinned AFTER it: cell 7 holds its §18 fixed value
    /// through every `CrankNicolson` step while the rest of the slab moves.
    #[test]
    fn crank_nicolson_keeps_a_fixed_value_cell_pinned() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        use crate::sources::{CellSelector, Source, SourceTerm};
        let hm = slab(SLAB_N, SLAB_H);
        let m = crate::GpuMesh::upload(&g, &hm)?;
        let cn = crate::timescheme::DdtScheme::CrankNicolson(0.5);
        let (mut st, t0) = slab_transport(&g, &hm, &m, cn)?;
        let pin = Source::new(&g, &hm, "pin", CellSelector::Cells(vec![7]), SourceTerm::FixedValue(0.25))?;
        st.sources_mut().push(pin);
        st.initialise(&g)?;
        let still = StillSlab::new(&g, &m, &hm)?;
        let flow = still.flow();
        for step in 0..3 {
            st.correct(&g, &flow, &still.nut)?;
            let got = g.download(&st.field().f)?;
            assert!(
                (f64::from(got[7]) - 0.25).abs() < crate::precision::roundoff_tol(1e-9) * 1.25,
                "step {step}: the pinned cell reads {}",
                got[7]
            );
            assert!(
                (f64::from(got[6]) - f64::from(t0[6])).abs() > 1.0e-6,
                "step {step}: the neighbour of the pinned cell did not move"
            );
        }
        Ok(())
    }

    /// **H1 (SPEC-LIT §133.17).** The laminar-diffusivity hook filled with
    /// `coeffs().alpha_laminar(nu)` on every cell and boundary face is the
    /// constant path bit for bit: a mass-weighted equation on a 4x4x4 box
    /// with a non-solenoidal flux, a density varying in space and time
    /// levels, a uniform non-zero `nu_t` and fixed values varying over the
    /// boundary, three steps. (c) twice the constant moves the answer, so
    /// (b) is not vacuous; (d) the hook on a constant-density equation is
    /// refused by name.
    #[test]
    fn a_laminar_diffusivity_field_filled_with_the_constant_is_the_constant_path() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        let hm = box3(4, 0.02);
        let m = crate::GpuMesh::upload(&g, &hm)?;
        let (n, nb) = (hm.n_cells, hm.n_boundary_faces);
        // Pr 0.05: a laminar diffusivity of 3e-4 m2/s, so the diffusion
        // number D dt/h^2 is 3e-3 and doubling it moves the answer.
        let coeffs = ScalarTransportCoeffs { pr: 0.05, prt: 0.7 };
        let rho = seeded_density(&g, &m, &hm)?;
        // `non_solenoidal_flux`'s shape at 1e-5 m3/s rather than 1e-3: still
        // not solenoidal in any cell, and its net outflow per cell stays well
        // below rho V/dt, so the system is well conditioned.
        let mut phi = crate::field::GpuSurfaceScalarField::zeros(&g, &m, "phi")?;
        g.write(
            &mut phi.f,
            &(0..hm.n_internal_faces).map(|i| 1e-5 * (0.7 + ((i as Scalar) * 0.19).sin())).collect::<Vec<_>>(),
        )?;
        g.write(&mut phi.bf, &(0..nb).map(|i| 1e-5 * (0.4 + ((i as Scalar) * 0.11).cos())).collect::<Vec<_>>())?;
        let u = crate::field::GpuVectorField::zeros(&g, &m, "U")?;
        let mut nut = GpuScalarField::zeros(&g, &m, "nut")?;
        let nl = nut.f.len();
        g.write(&mut nut.f, &vec![2e-5 as Scalar; nl])?;
        g.write(&mut nut.bf, &vec![2e-5 as Scalar; nb])?;
        let flow = FlowState::new(&u, &phi, 1.5e-5);
        let alpha = coeffs.alpha_laminar(flow.nu);

        let run = |lam: Option<Scalar>| -> Result<(Vec<Scalar>, Vec<Scalar>)> {
            let mut st = ScalarTransport::new(&g, &hm, &m, "Y_A", coeffs, mass_controls(0.004))?;
            st.use_mass_weighting(&g)?;
            let y0: Vec<Scalar> = (0..n).map(|i| 0.3 + 0.2 * ((i as Scalar) * 0.41).sin()).collect();
            let yb: Vec<Scalar> = (0..nb).map(|i| 0.4 + 0.3 * ((i as Scalar) * 0.23).cos()).collect();
            let fld = st.field_mut();
            g.write(&mut fld.f, &y0)?;
            g.write(&mut fld.bc_kind, &vec![crate::field::BcKind::FixedValue as crate::Label; nb])?;
            g.write(&mut fld.fr, &vec![1.0 as Scalar; nb])?;
            g.write(&mut fld.ref_value, &yb)?;
            st.initialise(&g)?;
            if let Some(v) = lam {
                st.use_laminar_diffusivity(&g)?;
                assert!(st.has_laminar_diffusivity());
                let f = st.laminar_diffusivity_mut().expect("the field was allocated");
                let len = f.f.len();
                g.write(&mut f.f, &vec![v; len])?;
                g.write(&mut f.bf, &vec![v; nb])?;
            }
            for _ in 0..3 {
                st.correct_with_density(&g, &flow, &nut, None, Some(&rho))?;
            }
            Ok((g.download(&st.field().f)?, g.download(&st.field().bf)?))
        };

        let (a_f, a_b) = run(None)?;
        let (b_f, b_b) = run(Some(alpha))?;
        assert_eq!(bits(&a_f), bits(&b_f), "psi.f: the hook filled with the constant must be the constant path");
        assert_eq!(bits(&a_b), bits(&b_b), "psi.bf: the hook filled with the constant must be the constant path");

        let (c_f, _) = run(Some(2.0 * alpha))?;
        let moved = a_f.iter().zip(&c_f).map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs()).fold(0.0, f64::max);
        let lo = a_f.iter().copied().fold(Scalar::INFINITY, Scalar::min);
        let hi = a_f.iter().copied().fold(Scalar::NEG_INFINITY, Scalar::max);
        println!(
            "  H1: {n} cells and {nb} boundary faces bitwise (psi in [{lo:.6}, {hi:.6}]); \
             twice the constant moves psi by {moved:.4e}"
        );
        assert!(moved > 1e-6, "twice the laminar diffusivity moved psi by only {moved:e}");

        let mut st = ScalarTransport::new(&g, &hm, &m, "Y_A", coeffs, mass_controls(0.004))?;
        let e = st.use_laminar_diffusivity(&g).expect_err("a constant-density equation must refuse the hook");
        let msg = e.to_string();
        assert!(
            msg.contains("use_laminar_diffusivity") && msg.contains("use_mass_weighting") && msg.contains("133.17"),
            "the refusal must name the hook, the way out and the section: {msg}"
        );
        assert!(!st.has_laminar_diffusivity());
        Ok(())
    }

    /// `(counter, f, f0, f00)` of a transport, `f`.. as bits.
    fn st_state(g: &crate::Gpu, st: &ScalarTransport) -> Result<(u64, [Vec<u64>; 3])> {
        let f = st.field();
        Ok((
            st.core.ddt.state.step,
            [bits(&g.download(&f.f)?), bits(&g.download(&f.f0)?), bits(&g.download(&f.f00)?)],
        ))
    }

    /// **T20-PLM-01 (T3).** A `StepPass::Continues` pass re-solves the step
    /// the last `Opens` pass opened against that step's own old levels, and
    /// is refused when there is no opened step (R-P1) or when a
    /// `begin_time_step` opening is unused (R-P2) - SPEC-LIT 13.3.
    #[test]
    fn a_continuing_pass_keeps_the_step_s_old_levels() -> Result<()> {
        use crate::timescheme::DdtScheme::{Backward, Euler};
        use crate::turbulence::StepPass::{Continues, Opens};
        let Some(g) = gpu() else { return Ok(()) };
        let hm = slab(SLAB_N, SLAB_H);
        let m = crate::GpuMesh::upload(&g, &hm)?;
        let still = StillSlab::new(&g, &m, &hm)?;
        let flow = still.flow();
        let nut = &still.nut;
        let mu = slab_mu();

        // (a) backward: Opens, Continues, Opens.
        let (mut st, _) = slab_transport(&g, &hm, &m, Backward)?;
        st.initialise(&g)?;
        let t0 = g.download(&st.field().f)?;
        st.correct_pass(&g, &flow, nut, Opens)?;
        let (step, lv) = st_state(&g, &st)?;
        assert_eq!(step, 0, "(a) after Opens #1");
        assert_slab_decay(&g.download(&st.field().f)?, &t0, slab_bdf2_decay(mu, 1), "(a) Opens #1");
        st.correct_pass(&g, &flow, nut, Continues)?;
        let (step, lv2) = st_state(&g, &st)?;
        assert_eq!(step, 0, "(a) after Continues");
        assert!(lv2[1] == lv[1] && lv2[2] == lv[2], "(a) the Continues pass moved f0 or f00");
        assert_slab_decay(&g.download(&st.field().f)?, &t0, slab_bdf2_decay(mu, 1), "(a) Continues");
        st.correct_pass(&g, &flow, nut, Opens)?;
        let (step, lv3) = st_state(&g, &st)?;
        assert_eq!(step, 1, "(a) after Opens #2");
        assert_eq!(lv3[2], bits(&t0), "(a) f00 after Opens #2 is t0");
        assert_slab_decay(&g.download(&st.field().f)?, &t0, slab_bdf2_decay(mu, 2), "(a) Opens #2");

        // (b) Euler: Opens then Continues.
        let (mut st, _) = slab_transport(&g, &hm, &m, Euler)?;
        st.initialise(&g)?;
        st.correct_pass(&g, &flow, nut, Opens)?;
        let (_, lv) = st_state(&g, &st)?;
        let t1 = g.download(&st.field().f)?;
        st.correct_pass(&g, &flow, nut, Continues)?;
        let (_, lv2) = st_state(&g, &st)?;
        assert_eq!(lv2[1], lv[1], "(b) the Continues pass moved f0");
        let t2 = g.download(&st.field().f)?;
        for (i, (a, b)) in t1.iter().zip(t2.iter()).enumerate() {
            let tol = crate::precision::roundoff_tol(1e-9) * (1.0 + f64::from(a.abs()));
            assert!(f64::from((a - b).abs()) <= tol, "(b) cell {i}: Opens {a}, Continues {b}");
        }

        // (c) `Opens` is `correct`, bit for bit.
        let (mut a, _) = slab_transport(&g, &hm, &m, Backward)?;
        let (mut b, _) = slab_transport(&g, &hm, &m, Backward)?;
        a.initialise(&g)?;
        b.initialise(&g)?;
        for _ in 0..3 {
            a.correct(&g, &flow, nut)?;
            b.correct_pass(&g, &flow, nut, Opens)?;
        }
        assert!(st_state(&g, &a)? == st_state(&g, &b)?, "(c) Opens is not correct");

        // (d) R-P1 after initialise.
        let r_p1 = "ScalarTransport::correct_pass (\"T\"): a StepPass::Continues pass re-solves \
                    the time step the last StepPass::Opens pass opened, and no step has been \
                    opened since construction or initialise (SPEC-LIT 13.3). Alternative: make \
                    the step's first pass StepPass::Opens.";
        let (mut st, _) = slab_transport(&g, &hm, &m, Backward)?;
        st.initialise(&g)?;
        let before = st_state(&g, &st)?;
        match st.correct_pass(&g, &flow, nut, Continues) {
            Err(Error::Config(msg)) => assert_eq!(msg, r_p1, "(d)"),
            other => panic!("(d): R-P1 expected, got {other:?}"),
        }
        assert!(st_state(&g, &st)? == before, "(d) the refusal moved the counter or a level");

        // (e) R-P2: a begin_time_step opening no correct has used.
        let r_p2 = "ScalarTransport::correct_pass (\"T\"): begin_time_step opened a time step \
                    that no correct has used, and a StepPass::Continues pass would leave it \
                    unused (SPEC-LIT 13.3). Alternative: make the step's first pass \
                    StepPass::Opens, which uses that opening.";
        let (mut st, _) = slab_transport(&g, &hm, &m, Backward)?;
        st.initialise(&g)?;
        st.correct(&g, &flow, nut)?;
        st.begin_time_step(&g)?;
        let before = st_state(&g, &st)?;
        assert_eq!(before.0, 1, "(e) after begin_time_step");
        match st.correct_pass(&g, &flow, nut, Continues) {
            Err(Error::Config(msg)) => assert_eq!(msg, r_p2, "(e)"),
            other => panic!("(e): R-P2 expected, got {other:?}"),
        }
        assert!(st_state(&g, &st)? == before, "(e) the refusal moved the counter or a level");
        st.correct_pass(&g, &flow, nut, Opens)?;
        let (step, lv) = st_state(&g, &st)?;
        assert_eq!(step, 1, "(e) Opens used the begin's opening");
        assert!(lv[1] == before.1[1] && lv[2] == before.1[2], "(e) Opens rotated again");
        Ok(())
    }
}
