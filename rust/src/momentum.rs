// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! The momentum equation, its Rhie-Chow face flux, and the buoyancy that
//! drives a plume.
//!
//! Written from:
//!   C. M. Rhie, W. L. Chow, *AIAA J.* 21 (1983) 1525-1532 - momentum
//!     interpolation on a collocated grid
//!   S. V. Patankar, D. B. Spalding, *Int. J. Heat Mass Transfer* 15 (1972)
//!     1787 and S. V. Patankar, *Numerical Heat Transfer and Fluid Flow*
//!     (1980), ch. 4 and 6 - SIMPLE and implicit under-relaxation
//!   J. P. Van Doormaal, G. D. Raithby, *Numer. Heat Transfer* 7 (1984)
//!     147-163 - SIMPLEC
//!   F. Moukalled, L. Mangani, M. Darwish, *The Finite Volume Method in
//!     Computational Fluid Dynamics*, Springer (2016), §15.4 and §15.6
//!   J. H. Ferziger, M. Peric, *Computational Methods for Fluid Dynamics*,
//!     §7.5 - body forces on faces
//!   E. A. Spiegel, G. Veronis, *ApJ* 131 (1960) 442 - the `dT/T << 1`
//!     condition Boussinesq needs, and therefore why it is not used here
//!   H. Jasak, PhD thesis, Imperial College (1996), ch. 3 - the operators this
//!     assembly is built out of
//!   ofgpu `SPEC-LIT.md` §5 (Rhie-Chow, SIMPLE, SIMPLEC) and §9 (buoyancy)
//!   ofgpu `SPEC-LIT.md` §13 - the time scheme `ddtSchemes` names, in full,
//!     rather than a steady/transient boolean
//! No GPL-licensed source was consulted.
//!
//! # What this module owns
//!
//! Everything between "here is `U`, `p`, `phi`, `nu_t` and `T`" and "here is
//! `rAU`, `HbyA` and `phi_HbyA`, and here is the corrected `phi` and `U` once
//! you have solved for `p`". The pressure equation itself is
//! [`crate::simple`], which drives this.
//!
//! # Three sources, one matrix
//!
//! The momentum equation is a vector equation, but `nu_eff`, `phi` and the
//! mesh are the same for all three components, so the matrix is too: the
//! discretisation of `ddt + div(phi, ·) - laplacian(nu_eff, ·)` does not know
//! which component it is acting on. Only the right-hand side differs - the
//! old-time level, the Dirichlet boundary values, the non-orthogonal
//! correction and the relaxation increment are all per component.
//!
//! So the assembly runs once per component into ONE [`GpuLduMatrix`], and the
//! only thing kept from each pass is its source, in the private `su`. The
//! `diag`, `upper` and `lower` the third pass leaves behind are bit-identical
//! to the first two passes' and are what all three solves use. The face work
//! is therefore done three times where it could be done once; that is a
//! deliberate trade of about two extra passes over the faces for the guarantee
//! that the boundary coefficients come out of the *same* tested operators the
//! scalar equations use, rather than out of a second, hand-rolled copy of
//! their formulae.
//!
//! # Why the pressure gradient and the body force are not in `su`
//!
//! `H` is defined (SPEC-LIT §5.1) as the momentum source *without* them:
//!
//! ```text
//! A_P u_P = H_P - (grad p)_P + b_P ,   A_P = diag/V ,   H = (b_other - Σ a_N u_N)/V
//! ```
//!
//! and `HbyA = rAU·H` is what gets interpolated onto faces. If the two force
//! terms were folded into `su` they would be interpolated with it - as *cell*
//! values - and the collocated checkerboard mode Rhie and Chow removed would
//! walk straight back in. They are therefore kept in a separate
//! [`Momentum::force`], added to the source only for the predictor solve
//! ([`momSolveSource`](../../cuda/momentum.cu)), and applied to the flux on
//! faces.
//!
//! `force` itself is `fvc::reconstruct` of a face flux, so even the predictor
//! never sees a cell-centred pressure gradient.
//!
//! # Two buoyancy forms, one force
//!
//! [`BuoyancyCoeffs`] carries the force in either of two forms: §9's density
//! ratio `g·(T_ref/T - 1)`, the default, and an opt-in Boussinesq
//! `-β(T - T_ref)·g` for cases whose temperature differences are small
//! enough to linearise. SPEC-LIT §121 states both, the relation between them,
//! and when each is the right one; the two run in separate kernels so §9's
//! SASS does not move.

use std::path::Path;

use cudarc::driver::{CudaFunction, PushKernelArg};

use crate::device::{cfg_for, DevBuf, Gpu, KernelSet};
use crate::distflow::FlowExchange;
use crate::error::{Error, Result};
use crate::field::{GpuScalarField, GpuSurfaceScalarField, GpuVectorField};
use crate::field_ops::{self, FieldKernels};
use crate::fv::{self, FvKernels};
use crate::fv::{GradScheme, SnGradScheme};
use crate::io::case::{DivScheme, SolverControls};
use crate::io::dict::FoamDict;
use crate::krylov::Sent;
use crate::ldu::GpuLduMatrix;
use crate::ldu_ops::{self, LduKernels};
use crate::mesh::GpuMesh;
use crate::mesh::ale::AleMesh;
use crate::rheology::{self, RheologyCoeffs, RheologyKernels};
use crate::solver::{self, SolverKernels, SolverPerformance, SolverWorkspace};
use crate::{Label, Scalar, Tensor, Vec3};

// ==========================================================================
//  Where one component's system is solved - SPEC-LIT 139.3 (PAR-10b)
// ==========================================================================

/// SPEC-LIT 13.1 (T20-TS-02): the refusal of a `CrankNicolson` momentum
/// equation on a decomposed run, shared by [`Momentum`]'s routed solve and
/// [`crate::simple::Simple::set_exchange`].
pub const CN_DECOMPOSED_MOMENTUM: &str = "distflow: ddtSchemes named \
    `CrankNicolson` on a decomposed momentum equation - the explicit half of \
    the theta weighting reads U^{n-1} at processor faces, whose halo is not \
    exchanged (SPEC-LIT 13.1). Alternative: `Euler` or `backward`.";

/// Where one velocity component's system is solved.
///
/// `None` (the default, and every existing path) is [`solver::solve`], the
/// call this module has always made, launch for launch. `Some` routes the
/// solve elsewhere: a distributed run's
/// [`SpmdMomentumRoute`](crate::distflow::SpmdMomentumRoute) puts the SPMD
/// Krylov of SPEC-LIT 138.5/138.6 in its place, so the residual norms are
/// the world's and every rank reports the same bits, instead of this rank's
/// alone.
pub trait ComponentRoute {
    fn solve_component(
        &mut self,
        gpu: &Gpu,
        psi: &mut DevBuf<Scalar>,
        a: &GpuLduMatrix,
        m: &GpuMesh,
        ctrl: &SolverControls,
    ) -> Result<SolverPerformance>;
}

// ==========================================================================
//  Buoyancy - SPEC-LIT §9
// ==========================================================================

/// Which expression the face body force evaluates - SPEC-LIT §121.3.
///
/// The density ratio of §9 is the default, so every case written before the
/// field existed keeps running §9's kernels bit for bit; Boussinesq is the
/// opt-in second form for cases whose temperature differences are small.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum BuoyancyForm {
    /// §9: b = g·(T_ref/T - 1). The default.
    #[default]
    DensityRatio,
    /// §121: b = -β(T - T_ref)·g, β in 1/K.
    Boussinesq { beta: Scalar },
}

impl BuoyancyForm {
    /// The two spellings every case format shares, in the order a refusal
    /// prints them - SPEC-LIT §121.7's lowering table has no third row.
    pub const NAMES: [&'static str; 2] = ["densityRatio", "boussinesq"];

    /// SPEC-LIT §121.7's lowering table, the ONE rule for all four case
    /// formats (JSONC `physics.buoyancy`/`physics.fluid.beta`, the OpenFOAM
    /// dictionary's `buoyancy`/`beta`, `buoyancy.model`/`buoyancy.beta`,
    /// `air.buoyancy`/`air.beta`), so there is one §13.4 contract and not
    /// four.
    ///
    /// `form_key`/`beta_key` are the keys AS THE CASE SPELLS THEM (e.g.
    /// `"physics.buoyancy"`, `"physics.fluid.beta"`); every refusal names the
    /// offending one. `beta` must be finite and `> 0` - a negative β (water
    /// below 4 °C) is refused rather than run, because §121.6's sign argument
    /// for `G_b` assumes `beta > 0`.
    pub fn lower(form_key: &str, form: &str, beta_key: &str, beta: Option<f64>) -> Result<Self> {
        match form {
            "densityRatio" => {
                if beta.is_some() {
                    return Err(Error::Config(format!(
                        "{beta_key}: the densityRatio form (b = g(TRef/T - 1)) reads \
                         no beta, so a case that writes both is contradicting itself \
                         (SPEC-LIT 13.4.1) - delete the beta entry, or write \
                         `boussinesq` if the linearised form is what was meant"
                    )));
                }
                Ok(Self::DensityRatio)
            }
            "boussinesq" => {
                let Some(b) = beta else {
                    return Err(Error::Config(format!(
                        "{beta_key}: the boussinesq form needs a beta, and there is no \
                         default - 1/T_ref is the ideal-gas value and a liquid's is an \
                         order of magnitude smaller, so the reader is not entitled to \
                         pick one (SPEC-LIT 121.7)"
                    )));
                };
                if !b.is_finite() || !(b > 0.0) {
                    return Err(Error::Config(format!(
                        "{beta_key}: beta = {b} 1/K - the boussinesq form needs a \
                         finite beta > 0, and the sign argument for G_b (SPEC-LIT \
                         121.6) assumes it"
                    )));
                }
                Ok(Self::Boussinesq { beta: b as Scalar })
            }
            other => Err(Error::Config(format!(
                "{form_key}: \"{other}\" is not a buoyancy form this solver has; \
                 available: {}",
                Self::NAMES.join(", ")
            ))),
        }
    }
}

/// The single number of SPEC-LIT §121.7's validity guard: the Boussinesq
/// linearisation is this tree's business only while
/// `beta * max|T - T_ref|` stays at or below it.
pub const BOUSSINESQ_VALIDITY_LIMIT: f64 = 0.1;

/// The body force per unit mass, `b = g·(T_ref/T - 1)`.
///
/// **Not Boussinesq.** Boussinesq linearises the density about `T_ref` and is
/// derived under `ΔT/T << 1` (Spiegel & Veronis 1960). A hot plume at 1173 K
/// against a 293 K ambient has `ΔT/T ≈ 3`, where `β·(T - T_ref)` overstates
/// the force by about a factor of three. The full ideal-gas ratio costs one
/// divide and is exact at constant pressure:
///
/// ```text
/// rho/rho_ref = T_ref/T        =>        b = g·(T_ref/T - 1)
/// ```
///
/// The sign is the thing to check first and the thing this crate tests first:
/// with `g = (0, 0, -9.81)` and `T_ref = 293.15`, a cell at 1173.15 K gives
/// `b = (0, 0, +7.36)` - upward - and at `T = T_ref` it is zero exactly, so an
/// isothermal case is undisturbed to the last bit. SPEC-LIT §121 offers the
/// Boussinesq form `-β(T - T_ref)·g` as an opt-in second form, for cases whose
/// `ΔT/T` is genuinely small enough to linearise.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuoyancyCoeffs {
    /// Gravitational acceleration, `constant/g`.
    pub g: Vec3,
    /// The temperature at which the fluid has its reference density.
    pub t_ref: Scalar,
    /// *DESIGN.* Floor applied to `T` before the divide. A corrupted or
    /// uninitialised zero would otherwise put an infinite force on one face
    /// and destroy the whole pressure field; 1 K is far below any temperature
    /// a real case carries, so it can only ever fire on nonsense.
    ///
    /// Only the density-ratio form reads it: (121.3) has no divide and no
    /// floor, so a Boussinesq [`Self::form`] ignores it entirely.
    pub t_min: Scalar,
    /// Which force law [`Self::at`] evaluates and
    /// [`Momentum::update_buoyancy`] launches - SPEC-LIT §121.3. The default
    /// names §9's density ratio, so every existing case runs bitwise the §9
    /// kernels it always ran; `Boussinesq { beta }` selects (121.2) instead.
    pub form: BuoyancyForm,
}

impl Default for BuoyancyCoeffs {
    /// Earth gravity down `-z` and a 300 K reference - the near-universal
    /// convention, and what a case with no `constant/g` gets.
    ///
    /// This default cannot silently invent a flow: a case with a uniform
    /// temperature has a uniform `b`, a uniform body force is a pure gradient,
    /// and the pressure field absorbs it exactly, leaving the velocity
    /// untouched. Both numbers are printed by every driver that reads them.
    fn default() -> Self {
        Self {
            g: Vec3::new(0.0, 0.0, -9.81),
            t_ref: 300.0,
            t_min: 1.0,
            form: BuoyancyForm::DensityRatio,
        }
    }
}

impl BuoyancyCoeffs {
    /// `b(T)` on the host - the same expression the kernel evaluates: §9's
    /// density ratio, or §121's (121.2), as [`Self::form`] names. The
    /// Boussinesq arm is written in exactly the order (121.3) states, the
    /// bracketed product first, and has no temperature floor because it has
    /// no divide.
    pub fn at(&self, t: Scalar) -> Vec3 {
        match self.form {
            BuoyancyForm::DensityRatio => {
                let t = if t > self.t_min { t } else { self.t_min };
                self.g * (self.t_ref / t - 1.0)
            }
            BuoyancyForm::Boussinesq { beta } => self.g * (-(beta * (t - self.t_ref))),
        }
    }

    /// True when gravity can do anything at all.
    pub fn is_active(&self) -> bool {
        self.g.mag_sqr() > 0.0
    }

    /// True when the case named the Boussinesq form - SPEC-LIT §121.7. The
    /// validity guard and the drivers' END lines read this rather than
    /// pattern-matching [`Self::form`], so the spelling of the test stays in
    /// one place.
    pub fn is_boussinesq(&self) -> bool {
        matches!(self.form, BuoyancyForm::Boussinesq { .. })
    }

    /// (121.8) `delta_B = beta * max_i |T_i - T_ref|`, in f64 on the host.
    /// `None` for [`BuoyancyForm::DensityRatio`], which has no beta to
    /// measure with; empty input is `Some(0.0)` - an isothermal field is
    /// inside the linearisation's reach by construction.
    ///
    /// A NaN temperature makes the result NaN. It must NOT be skipped by
    /// `max()`, whose contract silently returns the other operand - a NaN
    /// temperature is outside the guard's remit, not inside it.
    pub fn boussinesq_departure<I: IntoIterator<Item = Scalar>>(&self, temps: I) -> Option<f64> {
        let beta = match self.form {
            BuoyancyForm::Boussinesq { beta } => beta,
            BuoyancyForm::DensityRatio => return None,
        };
        let mut m = f64::NEG_INFINITY;
        for t in temps {
            let d = (f64::from(t) - f64::from(self.t_ref)).abs();
            if d.is_nan() {
                m = f64::NAN;
            } else if d > m {
                m = d;
            }
        }
        if m == f64::NEG_INFINITY {
            return Some(0.0);
        }
        Some(f64::from(beta) * m)
    }

    /// SPEC-LIT §121.7's validity guard, evaluated on the field the run
    /// starts from. [`BuoyancyForm::DensityRatio`] is never refused - §9's
    /// ratio is exact at any `ΔT`.
    ///
    /// * `delta_B <= 0.1`: the run proceeds.
    /// * otherwise, NaN included: strict mode is `Error::Refused`; under
    ///   `crate::io::contract::permissive()` the guard warns once and the
    ///   run continues.
    pub fn check_boussinesq_validity<I: IntoIterator<Item = Scalar>>(
        &self,
        setting: &str,
        temps: I,
    ) -> Result<()> {
        if !self.is_boussinesq() {
            return Ok(());
        }
        let Some(d) = self.boussinesq_departure(temps) else {
            return Ok(());
        };
        if d <= BOUSSINESQ_VALIDITY_LIMIT {
            return Ok(());
        }
        let beta = match self.form {
            BuoyancyForm::Boussinesq { beta } => beta,
            BuoyancyForm::DensityRatio => unreachable!("checked by is_boussinesq above"),
        };
        let msg = format!(
            "{setting}: boussinesq is outside its validity - beta = {:e} 1/K and \
             max|T - TRef| = {} K give beta*max|T - TRef| = {:.4}, past the 0.1 \
             limit (SPEC-LIT 121.7). The linearisation does not hold over this \
             temperature range: run the densityRatio form",
            f64::from(beta),
            d / f64::from(beta),
            d
        );
        if crate::io::contract::permissive() {
            crate::io::contract::warn_once(setting, &format!("-permissive: {msg}"));
            return Ok(());
        }
        Err(Error::Refused(format!(
            "{msg}\n  (run with -permissive to substitute a warning and continue)"
        )))
    }

    /// Read `constant/g` and `TRef`.
    ///
    /// `g` is accepted under either the `g` or the `value` key, because
    /// OpenFOAM's own `constant/g` uses `value` while the plume case this
    /// crate generates writes `g`. `TRef` is looked for in
    /// `physicalProperties` and then `transportProperties`, the two spellings
    /// in circulation.
    ///
    /// A missing file is not an error - it leaves the corresponding default in
    /// place, which is inert for an isothermal case.
    pub fn from_case(case_dir: &Path) -> Result<Self> {
        let mut c = Self::default();

        let gp = case_dir.join("constant").join("g");
        if gp.exists() {
            let d = FoamDict::read(&gp)?;
            let raw = d.get("g").or_else(|| d.get("value"));
            match raw {
                Some(s) => match parse_vector(s) {
                    Some(v) => c.g = v,
                    None => {
                        return Err(Error::Parse {
                            path: gp.display().to_string(),
                            msg: format!("cannot read a vector out of \"{s}\""),
                        })
                    }
                },
                None => {
                    return Err(Error::Parse {
                        path: gp.display().to_string(),
                        msg: "no `g` or `value` entry".to_string(),
                    })
                }
            }
        }

        for name in ["physicalProperties", "transportProperties"] {
            let p = case_dir.join("constant").join(name);
            if p.exists() {
                let d = FoamDict::read(&p)?;
                c.t_ref = d.scalar("TRef", c.t_ref);
                // SPEC-LIT §121.7: the SAME file names the form and, under
                // `boussinesq`, its beta. Absent `buoyancy` is the
                // density ratio, as every case written before §121.7 was.
                let word = d.get_or("buoyancy", "densityRatio").trim().trim_matches('"');
                let beta = match d.get("beta") {
                    None => None,
                    Some(raw) => match crate::io::dict::last_number(raw) {
                        Some(v) => Some(v),
                        None => {
                            return Err(Error::Parse {
                                path: p.display().to_string(),
                                msg: "beta: cannot read a number out of this entry - it is an \
                                      OpenFOAM dimensioned scalar, `beta [0 0 0 -1 0 0 0] 3.4e-3`"
                                    .to_string(),
                            })
                        }
                    },
                };
                c.form = BuoyancyForm::lower(
                    &format!("constant/{name}: buoyancy"),
                    word,
                    &format!("constant/{name}: beta"),
                    beta,
                )?;
                break;
            }
        }

        if !(c.t_ref > 0.0) {
            return Err(Error::Config(format!(
                "TRef is {}, and b = g*(TRef/T - 1) needs an absolute \
                 temperature",
                c.t_ref
            )));
        }

        Ok(c)
    }
}

/// The last parenthesised triple in a raw dictionary value.
///
/// `FoamDict` rejoins an entry's tokens, so `constant/g` reads back as
/// `[0 1 -2 0 0 0 0] (0 0 -9.81)`. Taking the LAST group is what makes the
/// dimension set in front of it harmless.
fn parse_vector(raw: &str) -> Option<Vec3> {
    let open = raw.rfind('(')?;
    let close = raw[open..].find(')')? + open;
    let mut it = raw[open + 1..close].split_whitespace();
    let x = it.next()?.parse::<f64>().ok()?;
    let y = it.next()?.parse::<f64>().ok()?;
    let z = it.next()?.parse::<f64>().ok()?;
    if it.next().is_some() {
        return None;
    }
    Some(Vec3::new(x as Scalar, y as Scalar, z as Scalar))
}

// ==========================================================================
//  Controls
// ==========================================================================

/// Everything the momentum equation reads out of a case.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MomentumControls {
    /// Kinematic laminar viscosity.
    pub nu: Scalar,

    pub u_solver: SolverControls,
    /// Implicit under-relaxation of the momentum matrix (Patankar §4.9).
    /// SPEC-LIT §5.2 recommends `≈ 0.7` against `alpha_p ≈ 0.3`.
    pub u_relax: Scalar,

    pub div_scheme: DivScheme,
    /// Subtract `V·(∇·u)` from the diagonal, SPEC-LIT §3.1. Costs one pass and
    /// saves the solution whenever `phi` is not yet solenoidal - which is
    /// every SIMPLE iteration but the last.
    pub bounded_convection: bool,

    /// `gradSchemes` for `grad(U)` - SPEC-LIT §3.5, §12.1, §12.2. Used for the
    /// deferred correction of `linearUpwind`/`cubic` and for the explicit
    /// non-orthogonal correction.
    pub grad_scheme: GradScheme,

    /// How much of the explicit over-relaxed correction of SPEC-LIT §2.4 is
    /// applied - `snGradSchemes`/`laplacianSchemes`, SPEC-LIT §12.3.
    /// Identically zero on an orthogonal mesh whatever this says.
    pub sn_grad: SnGradScheme,

    /// `SIMPLE/nNonOrthogonalCorrectors`: how many EXTRA times the momentum
    /// equation is reassembled and re-solved, each pass re-evaluating the
    /// explicit correction against the velocity the last pass produced
    /// (Jasak §3.4.3). This used to loop for the pressure equation only, so
    /// the momentum equation's correction was never iterated at all.
    pub n_non_orth_correctors: usize,

    /// The time scheme `ddtSchemes` named - SPEC-LIT 13. It used to be
    /// reduced to `steady`, which turned `backward` and `localEuler` into
    /// first-order Euler with nothing printed.
    pub ddt: crate::timescheme::DdtScheme,

    /// `maxCo` / `maxDeltaT`, read only by `localEuler` - SPEC-LIT 13.2.
    pub lts: crate::timescheme::LtsControls,

    /// Drop the time derivative and rely on under-relaxation instead
    /// (`ddtSchemes { default steadyState; }`). Derived from [`Self::ddt`].
    pub steady: bool,
    pub delta_t: Scalar,

    /// Include `div(nu_eff·(grad U)^T)`, the part of the stress divergence
    /// that a plain laplacian misses when the viscosity varies.
    ///
    /// Identically zero for a uniform `nu_eff`, so a laminar run pays only for
    /// two gradients it then multiplies by nothing. It matters wherever `nu_t`
    /// has a strong gradient - the edge of a shear layer, the first cell off a
    /// wall.
    pub variable_viscosity_stress: bool,

    /// Use SIMPLEC's `rAtU` in place of `rAU` (SPEC-LIT §5.3).
    pub simplec: bool,

    /// *DESIGN.* Floor on the SIMPLEC denominator as a fraction of the
    /// diagonal - see `momRatU` in `cuda/momentum.cu` for why one is needed at
    /// all. `0.1` caps `rAtU` at ten times `rAU`.
    pub simplec_floor: Scalar,

    /// Which closure supplies the LAMINAR viscosity - SPEC-LIT 38.
    ///
    /// [`crate::rheology::RheologyModel::Newtonian`] (the default) means
    /// [`Self::nu`] everywhere and is bitwise the pre-38 momentum equation:
    /// no rheology kernel is launched at all and `nu_lam` stays at the
    /// uniform buffer it was filled with. Anything else makes `nu` a field
    /// of the local strain-rate magnitude.
    pub rheology: RheologyCoeffs,
}

impl Default for MomentumControls {
    fn default() -> Self {
        Self {
            nu: 1e-5,
            u_solver: SolverControls::default(),
            u_relax: 0.7,
            div_scheme: DivScheme::Upwind,
            bounded_convection: true,
            grad_scheme: GradScheme::GAUSS,
            sn_grad: SnGradScheme::Corrected,
            n_non_orth_correctors: 0,
            ddt: crate::timescheme::DdtScheme::SteadyState,
            lts: crate::timescheme::LtsControls::default(),
            steady: true,
            delta_t: 1.0,
            variable_viscosity_stress: true,
            simplec: false,
            simplec_floor: 0.1,
            rheology: RheologyCoeffs::default(),
        }
    }
}

impl MomentumControls {
    /// Reciprocal timestep, zero when steady so `fvm_ddt_euler` writes nothing
    /// and no other branch is needed anywhere.
    pub fn r_delta_t(&self) -> Scalar {
        if self.steady {
            0.0
        } else {
            1.0 / self.delta_t
        }
    }

    fn validate(&self) -> Result<()> {
        if !(self.u_relax > 0.0 && self.u_relax <= 1.0) {
            return Err(Error::Config(format!(
                "relaxationFactors/equations/U is {}; implicit under-relaxation \
                 needs 0 < alpha <= 1 (SPEC-LIT §5.2)",
                self.u_relax
            )));
        }
        if !self.steady && !(self.delta_t > 0.0) {
            return Err(Error::Config(format!(
                "deltaT is {} but the momentum equation is transient",
                self.delta_t
            )));
        }
        if !(self.nu >= 0.0) {
            return Err(Error::Config(format!("nu is {}", self.nu)));
        }
        if self.simplec && !(self.simplec_floor > 0.0 && self.simplec_floor <= 1.0) {
            return Err(Error::Config(format!(
                "simplec_floor is {}; it is a fraction of the diagonal and must \
                 lie in (0, 1]",
                self.simplec_floor
            )));
        }
        self.rheology.validate("viscosityModel")?;

        // SPEC-LIT §38.5(ii). `div(nu grad(U)^T)` is identically zero for a
        // uniform viscosity and is NOT zero for any of the five closures, so
        // running one of them with the term switched off is a first-order
        // modelling error concentrated exactly where the physics is - at the
        // wall, and at the yield surface. §13.4 says that is refused BY NAME
        // rather than quietly accepted.
        if !self.rheology.is_newtonian() && !self.variable_viscosity_stress {
            return Err(Error::Config(format!(
                "viscosityModel {} needs the variable-viscosity stress term \
                 div(nu_eff grad(U)^T), which this case has switched off \
                 (SPEC-LIT 38.5 ii): for a non-uniform viscosity that term is \
                 not zero, and dropping it is a first-order error at every \
                 wall. Either leave the term on, or name viscosityModel \
                 Newtonian",
                self.rheology.model.name()
            )));
        }
        Ok(())
    }
}

// ==========================================================================
//  Kernels
// ==========================================================================

struct MomentumKernels {
    vec_component: CudaFunction,
    set_component: CudaFunction,
    copy_label: CudaFunction,
    add: CudaFunction,
    mul: CudaFunction,
    correct_velocity: CudaFunction,
    mag: CudaFunction,
    rau: CudaFunction,
    ratu: CudaFunction,
    hbya: CudaFunction,
    solve_source: CudaFunction,
    stress: CudaFunction,
    face_interp: CudaFunction,
    face_interp_boundary: CudaFunction,
    buoyancy: CudaFunction,
    buoyancy_boundary: CudaFunction,
    // SPEC-LIT §121: the Boussinesq pair, launched only when
    // `BuoyancyCoeffs::form` names `Boussinesq`. Kept beside the §9 pair, not
    // instead of it, so the §9 kernels are untouched.
    boussinesq: CudaFunction,
    boussinesq_boundary: CudaFunction,
    phi_hbya: CudaFunction,
    phi_hbya_boundary: CudaFunction,
    force_flux: CudaFunction,
    force_flux_boundary: CudaFunction,
    correct_flux: CudaFunction,
    correct_flux_boundary: CudaFunction,
    // SPEC-LIT 139.10 (PAR-14): the Rhie-Chow processor-face fix-ups,
    // launched right after the boundary kernels on a mesh that has
    // processor faces and never on any other (`n_proc_faces == 0`).
    face_interp_proc: CudaFunction,
    phi_hbya_proc: CudaFunction,
}

impl MomentumKernels {
    fn new(gpu: &Gpu) -> Result<Self> {
        let k = KernelSet::new(gpu, crate::kernels::MOMENTUM)?;
        Ok(Self {
            vec_component: k.func("momVecComponent")?,
            set_component: k.func("momSetComponent")?,
            copy_label: k.func("momCopyLabel")?,
            add: k.func("momAdd")?,
            mul: k.func("momMul")?,
            correct_velocity: k.func("momCorrectVelocity")?,
            mag: k.func("momMag")?,
            rau: k.func("momRau")?,
            ratu: k.func("momRatU")?,
            hbya: k.func("momHbyA")?,
            solve_source: k.func("momSolveSource")?,
            stress: k.func("momStressCorrection")?,
            face_interp: k.func("momFaceInterp")?,
            face_interp_boundary: k.func("momFaceInterpBoundary")?,
            buoyancy: k.func("momBuoyancyFlux")?,
            buoyancy_boundary: k.func("momBuoyancyFluxBoundary")?,
            boussinesq: k.func("momBoussinesqFlux")?,
            boussinesq_boundary: k.func("momBoussinesqFluxBoundary")?,
            phi_hbya: k.func("momPhiHbyA")?,
            phi_hbya_boundary: k.func("momPhiHbyABoundary")?,
            force_flux: k.func("momForceFlux")?,
            force_flux_boundary: k.func("momForceFluxBoundary")?,
            correct_flux: k.func("momCorrectFlux")?,
            correct_flux_boundary: k.func("momCorrectFluxBoundary")?,
            face_interp_proc: k.func("momFaceInterpProc")?,
            phi_hbya_proc: k.func("momPhiHbyAProc")?,
        })
    }
}

// ==========================================================================
//  S18  A whole-field source registry for the momentum equation
// ==========================================================================

/// The whole-field volumetric sources on the momentum equation - SPEC-LIT
/// S18's registry pattern, specialised to S5's KINEMATIC units (`m/s^2`
/// explicit, `1/s` implicit), exactly as [`crate::energy::EnergySources`]
/// specialises it to S26's `W/m^3` and `W/(m^3 K)`.
///
/// *DESIGN.* [`crate::sources::SourceSet`] already carries S18's sources and
/// is not this. A `SourceSet` entry is a CONSTANT over a geometric zone,
/// fixed at setup; what a dispersed phase produces is a whole-mesh field that
/// changes every step and is zero almost everywhere until the spray arrives.
/// Putting a device buffer inside [`crate::sources::SourceTerm`] would make
/// that enum non-`Copy` and rewrite every `match` on it in the crate, and
/// `CellZone`'s "an empty zone is a configuration error" rule is exactly
/// wrong for a source that is legitimately zero for the first hundred steps.
/// So this is a second registry with the same shape as the energy one, and
/// the two together are S18.
///
/// **Nothing here knows what produced the field.** A dispersed phase, a
/// canopy drag model and an actuator disc all register the same two arrays;
/// the assembly reads them without asking.
///
/// # Contract
///
/// * `su` is an ACCELERATION, `m/s^2`, added to the right-hand side.
/// * `sp` is the true `S_p` of `S = S_u + S_p u`, `1/s`, and must be `<= 0`
///   in every cell (Patankar S4.2 / SPEC-LIT S3.4). Nothing here can check
///   that without a device-side reduction on every registration; the producer
///   guarantees it, and [`crate::parcels::couple::ParcelCoupling`] - the
///   first producer - does so by construction rather than by clamping.
/// * Call [`Self::clear`] once at the top of every outer iteration, before
///   anything registers, or a source from two iterations ago is still in.
/// * **Nothing registered is nothing applied.** With no registration the
///   assembly launches no kernel over these arrays at all, so a case with no
///   field source is bitwise the case this struct did not exist in. That is
///   S68.10's "no parcels, no change" property, and it is a property of this
///   file rather than a measurement.
pub struct MomentumSources {
    su: DevBuf<Vec3>,
    sp: DevBuf<Scalar>,
    fldk: FieldKernels,
    /// How many contributions the current outer iteration has taken. Host
    /// side, and the only thing the assembly branches on.
    registered: usize,
    n: usize,
}

impl MomentumSources {
    pub fn new(gpu: &Gpu, m: &GpuMesh) -> Result<Self> {
        let n = m.n_cells;
        // SPEC-LIT 139.1: the accumulators carry the halo (`n_local`); `n`
        // stays the owned count the launches run over.
        let n_local = m.n_local().max(1);
        Ok(Self {
            su: gpu.zeros(n_local)?,
            sp: gpu.zeros(n_local)?,
            fldk: FieldKernels::new(gpu)?,
            registered: 0,
            n,
        })
    }

    /// Zero both accumulators and forget every registration.
    pub fn clear(&mut self, gpu: &Gpu) -> Result<()> {
        let n = self.n;
        let Self { su, sp, fldk, .. } = self;
        field_ops::set_field_vector(gpu, fldk, su, Vec3::ZERO, n)?;
        field_ops::set_field(gpu, fldk, sp, 0.0, n)?;
        self.registered = 0;
        Ok(())
    }

    fn check_len(&self, len: usize, who: &str) -> Result<()> {
        if len < self.n {
            return Err(Error::Config(format!(
                "MomentumSources::{who}: contribution has {len} elements, the \
                 mesh has {} cells",
                self.n
            )));
        }
        Ok(())
    }

    /// `su += contribution`, m/s2.
    pub fn register_explicit(&mut self, gpu: &Gpu, contribution: &DevBuf<Vec3>) -> Result<()> {
        self.check_len(contribution.len(), "register_explicit")?;
        let n = self.n;
        {
            let Self { su, fldk, .. } = self;
            field_ops::add_field_vector(gpu, fldk, su, contribution, n)?;
        }
        self.registered += 1;
        Ok(())
    }

    /// `sp += contribution`, 1/s. The caller's `contribution` must be `<= 0`
    /// in every cell.
    pub fn register_implicit_sink(
        &mut self,
        gpu: &Gpu,
        contribution: &DevBuf<Scalar>,
    ) -> Result<()> {
        self.check_len(contribution.len(), "register_implicit_sink")?;
        let n = self.n;
        {
            let Self { sp, fldk, .. } = self;
            field_ops::add_field(gpu, fldk, sp, contribution, n)?;
        }
        self.registered += 1;
        Ok(())
    }

    /// The accumulated acceleration, m/s2.
    pub fn su(&self) -> &DevBuf<Vec3> {
        &self.su
    }

    /// The accumulated `S_p`, 1/s, `<= 0` by the producer's contract.
    pub fn sp(&self) -> &DevBuf<Scalar> {
        &self.sp
    }

    /// Whether anything registered since the last [`Self::clear`]. False
    /// means the assembly touches neither array.
    pub fn is_active(&self) -> bool {
        self.registered > 0
    }
}

// ==========================================================================
//  Momentum
// ==========================================================================

/// The momentum equation and the Rhie-Chow flux built from it.
///
/// Borrows the mesh for its whole life, which is what `'m` is: nothing here
/// makes sense against a different mesh and the compiler now says so.
pub struct Momentum<'m> {
    m: &'m GpuMesh,
    ctrl: MomentumControls,
    buoyancy: BuoyancyCoeffs,

    fvk: FvKernels,
    lduk: LduKernels,
    fldk: FieldKernels,
    solk: SolverKernels,
    mk: MomentumKernels,
    srck: crate::sources::SourceKernels,

    /// Volumetric sources on this equation - SPEC-LIT 18. Empty by default,
    /// which is the momentum equation this struct used to assemble.
    sources: crate::sources::SourceSet,

    /// The whole-field half of SPEC-LIT 18's registry - see
    /// [`MomentumSources`]. Inert until something registers.
    field_sources: MomentumSources,

    /// The `ddt(U)` term - SPEC-LIT 13.
    pub ddt: crate::timescheme::Ddt,

    a: GpuLduMatrix,
    ws: SolverWorkspace,

    /// SPEC-LIT 139.3 (PAR-10b): where the three component systems are
    /// solved. `None` - the default from [`Self::new`], and every path the
    /// crate shipped before it - is [`solver::solve`], launch for launch.
    route: Option<Box<dyn ComponentRoute + 'm>>,

    /// The scalar view of one velocity component; refilled per component.
    uc: GpuScalarField,

    /// Per-component momentum source, WITHOUT the pressure gradient and the
    /// body force. Packed as a `Vec3` so one buffer holds all three.
    su: DevBuf<Vec3>,
    /// `b - grad p`, reconstructed from faces. See the module note.
    force: DevBuf<Vec3>,
    hbya: DevBuf<Vec3>,
    /// The explicit `div(nu_eff (grad U)^T)` term.
    stress: DevBuf<Vec3>,

    rau: DevBuf<Scalar>,
    /// `A·1`, whose row sums give SIMPLEC its denominator.
    ones: DevBuf<Scalar>,
    row_sum: DevBuf<Scalar>,
    /// `A·u` for one component.
    au: DevBuf<Scalar>,
    tmp_cell: DevBuf<Scalar>,
    /// `[n_cells]` the `M psi^{n-1}` scratch of
    /// [`crate::timescheme::Ddt::add_theta_weighted`] (SPEC-LIT 13.1,
    /// T20-TS-02). `Some` only when the gated scheme is `CrankNicolson`, so
    /// every other scheme allocates exactly what it did.
    theta_scratch: Option<DevBuf<Scalar>>,

    grad_uc: DevBuf<Vec3>,
    grad_u: DevBuf<Tensor>,
    grad_nu: DevBuf<Vec3>,
    grad_p: DevBuf<Vec3>,

    /// The LAMINAR viscosity, per cell and per boundary face - SPEC-LIT 38.5(i).
    ///
    /// Filled once with the uniform `ctrl.nu` and left alone under
    /// [`crate::rheology::RheologyModel::Newtonian`], which is what makes the
    /// default path bitwise what it was. A non-Newtonian model rewrites it
    /// once per outer iteration from the strain-rate magnitude.
    nu_lam: DevBuf<Scalar>,
    b_nu_lam: DevBuf<Scalar>,
    /// `gdot = sqrt(2 D:D)`, per cell and per boundary face - SPEC-LIT 38.1,
    /// 38.5(iii). Allocated whatever the model, so selecting one is a launch
    /// rather than an allocation.
    gdot: DevBuf<Scalar>,
    b_gdot: DevBuf<Scalar>,
    /// `None` under a Newtonian case: the module is never loaded and no
    /// kernel of it is ever launched.
    rheok: Option<RheologyKernels>,

    /// `nu + nu_t`, with boundary values, so both a gradient and a face
    /// interpolation can be taken of it.
    nu_eff: GpuScalarField,
    nu_eff_face: GpuSurfaceScalarField,
    /// `nu_eff_f·|Sf|`, the laplacian's coefficient.
    nu_eff_mag_sf: GpuSurfaceScalarField,

    /// `|U|`, the scalar a limited convection scheme forms its ratio from.
    u_mag: GpuScalarField,
    grad_u_mag: DevBuf<Vec3>,

    w: DevBuf<Scalar>,
    bw: DevBuf<Scalar>,

    rauf: GpuSurfaceScalarField,
    /// `rAU_f·|Sf|`, the pressure laplacian's coefficient.
    rauf_mag_sf: GpuSurfaceScalarField,
    t_face: GpuSurfaceScalarField,
    /// `(T_ref/T_f - 1)·(g·Sf)`.
    phib: GpuSurfaceScalarField,
    /// `|Sf|·snGrad(p)`.
    sn_grad_p: GpuSurfaceScalarField,
    phi_hbya: GpuSurfaceScalarField,
    force_flux: GpuSurfaceScalarField,
}

impl<'m> Momentum<'m> {
    pub fn new(
        gpu: &Gpu,
        m: &'m GpuMesh,
        ctrl: MomentumControls,
        buoyancy: BuoyancyCoeffs,
    ) -> Result<Self> {
        ctrl.validate()?;
        if !(buoyancy.t_ref > 0.0) || !(buoyancy.t_min > 0.0) {
            return Err(Error::Config(format!(
                "buoyancy: TRef = {} and t_min = {}; b = g*(TRef/T - 1) needs \
                 both positive",
                buoyancy.t_ref, buoyancy.t_min
            )));
        }
        // SPEC-LIT §121.3: the Boussinesq force is refused by name on a
        // non-finite beta. There is no floor downstream to catch it - (121.3)
        // propagates a NaN - so the refusal is the only guard.
        if let BuoyancyForm::Boussinesq { beta } = buoyancy.form {
            if !beta.is_finite() {
                return Err(Error::Config(format!(
                    "buoyancy: Boussinesq beta is {beta}; b = -beta*(T - TRef)*g \
                     needs a finite expansion coefficient"
                )));
            }
        }

        let nif = m.n_internal_faces;
        let nbf = m.n_boundary_faces;

        // A zero-length device allocation is an error rather than an empty
        // buffer, so degenerate counts get one element nothing reads.
        // SPEC-LIT 139.1: the cell buffers carry the halo (`n_local`); the
        // face buffers stay face-sized.
        let one = |k: usize| k.max(1);
        let n_local = m.n_local();

        let mut ones = gpu.zeros::<Scalar>(one(n_local))?;
        gpu.write(&mut ones, &vec![1.0 as Scalar; one(n_local)])?;

        // SPEC-LIT 38.5(i): the laminar viscosity is a FIELD, seeded with the
        // case's own uniform `nu`. Under a Newtonian model nothing ever
        // rewrites it, and `nu_lam[i] + nu_t[i]` is then the same IEEE-754
        // addition `nu_t[i] + nu` was.
        let mut nu_lam = gpu.zeros::<Scalar>(one(n_local))?;
        gpu.write(&mut nu_lam, &vec![ctrl.nu; one(n_local)])?;
        let mut b_nu_lam = gpu.zeros::<Scalar>(one(nbf))?;
        gpu.write(&mut b_nu_lam, &vec![ctrl.nu; one(nbf)])?;

        let rheok = if ctrl.rheology.is_newtonian() {
            None
        } else {
            Some(RheologyKernels::new(gpu)?)
        };

        let mut mom = Self {
            m,
            ctrl,
            buoyancy,

            fvk: FvKernels::new(gpu)?,
            lduk: LduKernels::new(gpu)?,
            fldk: FieldKernels::new(gpu)?,
            solk: SolverKernels::new(gpu)?,
            mk: MomentumKernels::new(gpu)?,
            srck: crate::sources::SourceKernels::new(gpu)?,
            sources: crate::sources::SourceSet::new(),
            field_sources: MomentumSources::new(gpu, m)?,
            // `relaxed = u_relax < 1.0`: a PISO/PIMPLE momentum equation left
            // at its default `relaxationFactors == 1` is exactly the
            // condition under which `CrankNicolson` is reachable
            // (`timescheme::Ddt::new_with_relax`, SPEC-LIT §13.1/§14).
            ddt: crate::timescheme::Ddt::new_with_relax(
                gpu,
                m,
                ctrl.ddt.reconciled(ctrl.steady),
                ctrl.delta_t,
                ctrl.lts,
                ctrl.u_relax < 1.0,
            )?,

            a: GpuLduMatrix::new(gpu, m)?,
            ws: SolverWorkspace::for_mesh(gpu, m)?,

            // SPEC-LIT 139.3 (PAR-10b): unrouted. Nothing existing sets a
            // route, so nothing existing changes what it launches.
            route: None,

            uc: GpuScalarField::zeros(gpu, m, "Ucmpt")?,

            su: gpu.zeros(one(n_local))?,
            force: gpu.zeros(one(n_local))?,
            hbya: gpu.zeros(one(n_local))?,
            stress: gpu.zeros(one(n_local))?,

            rau: gpu.zeros(one(n_local))?,
            ones,
            row_sum: gpu.zeros(one(n_local))?,
            au: gpu.zeros(one(n_local))?,
            tmp_cell: gpu.zeros(one(n_local))?,
            theta_scratch: None,

            grad_uc: gpu.zeros(one(n_local))?,
            grad_u: gpu.zeros(one(n_local))?,
            grad_nu: gpu.zeros(one(n_local))?,
            grad_p: gpu.zeros(one(n_local))?,

            nu_lam,
            b_nu_lam,
            gdot: gpu.zeros(one(n_local))?,
            b_gdot: gpu.zeros(one(nbf))?,
            rheok,

            nu_eff: GpuScalarField::zeros(gpu, m, "nuEff")?,
            nu_eff_face: GpuSurfaceScalarField::zeros(gpu, m, "nuEfff")?,
            nu_eff_mag_sf: GpuSurfaceScalarField::zeros(gpu, m, "nuEffMagSf")?,

            u_mag: GpuScalarField::zeros(gpu, m, "magU")?,
            grad_u_mag: gpu.zeros(one(n_local))?,

            w: gpu.zeros(one(nif))?,
            bw: gpu.zeros(one(nbf))?,

            rauf: GpuSurfaceScalarField::zeros(gpu, m, "rAUf")?,
            rauf_mag_sf: GpuSurfaceScalarField::zeros(gpu, m, "rAUfMagSf")?,
            t_face: GpuSurfaceScalarField::zeros(gpu, m, "Tf")?,
            phib: GpuSurfaceScalarField::zeros(gpu, m, "phib")?,
            sn_grad_p: GpuSurfaceScalarField::zeros(gpu, m, "snGradP")?,
            phi_hbya: GpuSurfaceScalarField::zeros(gpu, m, "phiHbyA")?,
            force_flux: GpuSurfaceScalarField::zeros(gpu, m, "forceFlux")?,
        };
        // SPEC-LIT 13.1 (T20-TS-02): the `M psi^{n-1}` scratch exists for the
        // gated `CrankNicolson` only, allocated last so every other scheme
        // allocates exactly what it did, in the same order.
        if matches!(mom.ddt.scheme, crate::timescheme::DdtScheme::CrankNicolson(_)) {
            mom.theta_scratch = Some(gpu.zeros(one(m.n_cells))?);
        }
        Ok(mom)
    }

    // ---- accessors --------------------------------------------------------

    pub fn controls(&self) -> &MomentumControls {
        &self.ctrl
    }

    /// Change the implicit under-relaxation factor between solves.
    ///
    /// PIMPLE switches relaxation OFF on its final outer corrector so the time
    /// step ends on the unrelaxed equations - `SPEC-LIT` §14. That is a
    /// per-iteration decision the outer loop makes, not a property of the
    /// case, so it cannot live in the controls the momentum equation was
    /// built with. Validated here rather than trusted: `alpha <= 0` would put
    /// a zero or a negative number on the diagonal.
    pub fn set_relaxation(&mut self, alpha: Scalar) -> Result<()> {
        if !(alpha > 0.0 && alpha <= 1.0) {
            return Err(Error::Config(format!(
                "momentum relaxation factor {alpha} is outside (0, 1] (SPEC-LIT §5.2)"
            )));
        }
        self.ctrl.u_relax = alpha;
        Ok(())
    }

    /// The relaxation factor the case asked for, which
    /// [`Momentum::set_relaxation`] may have temporarily replaced.
    pub fn relaxation(&self) -> Scalar {
        self.ctrl.u_relax
    }

    /// SPEC-LIT §100.14: write the laminar viscosity, per cell and per
    /// boundary face - (S100.14)'s `mu(T)/rho_f` from a case's curve. Between
    /// two outer iterations, never inside a captured region. Refused under a
    /// non-Newtonian model, whose `update_rheology` owns the same two arrays.
    pub fn set_laminar_viscosity(&mut self, gpu: &Gpu, nu: &[Scalar], b_nu: &[Scalar]) -> Result<()> {
        if self.rheok.is_some() {
            return Err(Error::Config(format!(
                "Momentum::set_laminar_viscosity: the viscosityModel is {}, whose rheology \
                 writes the laminar viscosity; a curve in T and a non-Newtonian model cannot \
                 both write it (SPEC-LIT 100.14)",
                self.ctrl.rheology.model.name()
            )));
        }
        let (n, nbf) = (self.m.n_cells, self.m.n_boundary_faces);
        if nu.len() != n || b_nu.len() != nbf {
            return Err(Error::Config(format!(
                "Momentum::set_laminar_viscosity: {} cell and {} face values for a mesh of {n} \
                 cells and {nbf} boundary faces (SPEC-LIT 100.14)",
                nu.len(),
                b_nu.len()
            )));
        }
        gpu.write(&mut self.nu_lam, nu)?;
        gpu.write(&mut self.b_nu_lam, b_nu)
    }

    /// The laminar viscosity's boundary-face values, whoever wrote them: the
    /// constant, a curve (§100.14) or a non-Newtonian model (§38). With
    /// `nu_t`'s own it is the wall diffusivity of the matrix (SPEC-LIT §166.3).
    pub fn boundary_laminar_viscosity(&self) -> &DevBuf<Scalar> {
        &self.b_nu_lam
    }

    /// Volumetric sources on the momentum equation - SPEC-LIT §18.
    ///
    /// A body force per unit mass, or Darcy-Forchheimer porous drag. The drag
    /// goes on the DIAGONAL, so it reaches `rAU` and therefore the pressure
    /// equation as well: a porous zone resists the flux, not only the
    /// predictor, which is what makes it behave like a filter rather than like
    /// a relaxation factor.
    pub fn sources_mut(&mut self) -> &mut crate::sources::SourceSet {
        &mut self.sources
    }

    pub fn sources(&self) -> &crate::sources::SourceSet {
        &self.sources
    }

    /// SPEC-LIT S18's whole-field source registry on this equation - what a
    /// dispersed phase, a canopy or an actuator disc pushes into. Clear it
    /// at the top of every outer iteration and register after.
    pub fn field_sources_mut(&mut self) -> &mut MomentumSources {
        &mut self.field_sources
    }

    pub fn field_sources(&self) -> &MomentumSources {
        &self.field_sources
    }

    pub fn buoyancy(&self) -> &BuoyancyCoeffs {
        &self.buoyancy
    }

    /// The momentum matrix. After [`Momentum::solve`] its `diag`, `upper` and
    /// `lower` are the ones all three components were solved with.
    pub fn matrix(&self) -> &GpuLduMatrix {
        &self.a
    }

    /// SPEC-LIT 139.3 (PAR-10b): set where the three component systems are
    /// solved. `None` restores [`solver::solve`], launch for launch the call
    /// this module always made.
    pub fn set_route(&mut self, route: Option<Box<dyn ComponentRoute + 'm>>) {
        self.route = route;
    }

    /// True when a route is set - the three component solves go through
    /// [`ComponentRoute::solve_component`], not [`solver::solve`].
    pub fn has_route(&self) -> bool {
        self.route.is_some()
    }

    /// `rAU = V/diag`, or SIMPLEC's `rAtU`.
    pub fn rau(&self) -> &DevBuf<Scalar> {
        &self.rau
    }

    pub fn hbya(&self) -> &DevBuf<Vec3> {
        &self.hbya
    }

    /// `b - grad p`, per unit mass, reconstructed from face fluxes.
    pub fn force(&self) -> &DevBuf<Vec3> {
        &self.force
    }

    pub fn phi_hbya(&self) -> &GpuSurfaceScalarField {
        &self.phi_hbya
    }

    /// The pressure laplacian's coefficient, `(rAU_f·|Sf|, rAU_b·|Sf_b|)`.
    pub fn pressure_laplacian_coeffs(&self) -> (&DevBuf<Scalar>, &DevBuf<Scalar>) {
        (&self.rauf_mag_sf.f, &self.rauf_mag_sf.bf)
    }

    /// The three surface fields SPEC-LIT §53.2's porous jump divides by
    /// `(1 + R D_f)`: `phi_HbyA`, `rAU_f` and `rAU_f|Sf|`, mutably and in one
    /// borrow.
    ///
    /// **Computes nothing.** It exists because (S53.4) says all three carry
    /// the same face conductance into the pressure equation and must be
    /// scaled together - the matrix coefficient, the flux corrector's
    /// coefficient and the right-hand side - and because handing out three
    /// separate `&mut` would not compile. Nothing in this file reads or
    /// writes them differently because it exists, which is why §53's default
    /// is unmoved by construction: this accessor is the whole of the change
    /// to `momentum.rs`.
    pub fn jump_targets(
        &mut self,
    ) -> (
        &mut GpuSurfaceScalarField,
        &mut GpuSurfaceScalarField,
        &mut GpuSurfaceScalarField,
    ) {
        (&mut self.phi_hbya, &mut self.rauf, &mut self.rauf_mag_sf)
    }

    /// The gradient of `p`, as of the last [`Momentum::update_p_gradient`].
    pub fn grad_p(&self) -> &DevBuf<Vec3> {
        &self.grad_p
    }

    /// The face buoyancy flux - §9's `(T_ref/T_f - 1)(g·Sf)`, or §121's
    /// `-β(T_f - T_ref)(g·Sf)`, as [`BuoyancyCoeffs::form`] names.
    pub fn buoyancy_flux(&self) -> &GpuSurfaceScalarField {
        &self.phib
    }

    /// Shared with the pressure side so the whole solver allocates one Krylov
    /// workspace rather than two.
    pub fn workspace_mut(&mut self) -> &mut SolverWorkspace {
        &mut self.ws
    }

    pub fn workspace(&self) -> &SolverWorkspace {
        &self.ws
    }

    pub fn solver_kernels(&self) -> &SolverKernels {
        &self.solk
    }

    // ---- launch helpers ---------------------------------------------------

    // ---- the component view ----------------------------------------------

    /// Fill [`Momentum::uc`] with component `cmpt` of `u`, boundary state and
    /// all, so every scalar operator in [`crate::fv`] can be applied to it
    /// unchanged.
    ///
    /// `fr` and `bc_kind` are shared by the three components. That is exact for
    /// every condition except a symmetry plane on a vector, where the true
    /// condition is the tensor `(I - n⊗n)` and no per-component scalar `fr`
    /// can express it. `cuda/field.cu` documents the crate-wide treatment: the
    /// matrix sees zero-gradient and the normal component is removed
    /// explicitly when the boundary values are evaluated. On top of that, this
    /// module gives a symmetry face zero flux and zero body force, so the only
    /// residue of the approximation is the normal component's diffusive
    /// coefficient.
    fn fill_component(&mut self, gpu: &Gpu, u: &GpuVectorField, cmpt: Label) -> Result<()> {
        let n = self.m.n_cells;
        let nbf = self.m.n_boundary_faces;

        // Disjoint field borrows: the kernel handles come out of `mk` while
        // `uc` is written through `&mut`.
        let Self { mk, uc, fldk, .. } = self;

        launch_component(gpu, &mk.vec_component, &mut uc.f, &u.f, cmpt, n)?;
        launch_component(gpu, &mk.vec_component, &mut uc.f0, &u.f0, cmpt, n)?;
        // psi^{n-2} as well, or BDF2 differences against whatever the
        // allocation held - which is zero, and looks like a solution that
        // jumped.
        launch_component(gpu, &mk.vec_component, &mut uc.f00, &u.f00, cmpt, n)?;
        launch_component(gpu, &mk.vec_component, &mut uc.bf, &u.bf, cmpt, nbf)?;
        launch_component(gpu, &mk.vec_component, &mut uc.ref_value, &u.ref_value, cmpt, nbf)?;
        launch_component(gpu, &mk.vec_component, &mut uc.ref_grad, &u.ref_grad, cmpt, nbf)?;

        field_ops::copy_field(gpu, fldk, &mut uc.fr, &u.fr, nbf)?;

        if nbf > 0 {
            let nl = nbf as Label;
            let f = mk.copy_label.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut uc.bc_kind)
                    .arg(&u.bc_kind)
                    .arg(&nl)
                    .launch(cfg_for(nbf))?;
            }
        }

        Ok(())
    }

    // ---- viscosity --------------------------------------------------------

    /// The LAMINAR viscosity field, from the local strain-rate magnitude -
    /// SPEC-LIT §38.
    ///
    /// A no-op under [`crate::rheology::RheologyModel::Newtonian`]: nothing
    /// is launched, `nu_lam` keeps the uniform `ctrl.nu` it was filled with,
    /// and `update_viscosity` is then bitwise the pre-§38 pass. That is not a
    /// happy accident, it is the whole selection rule of §38.7, and
    /// [`Self::the_uniform_buffer_is_the_scalar_bitwise`] measures it.
    ///
    /// The chain is §38.1's, and every link of it already existed:
    ///
    /// ```text
    /// grad(U)  fvc_grad_vector   Green-Gauss gather over the cell->face CSR
    /// gdot     turbStrainRateMag sqrt(2 symm(grad U):symm(grad U))
    /// nu       rheoApparentViscosity
    /// gdot_b   rheoStrainRateBoundary   the wall-normal derivative of the
    ///                                   tangential velocity, face-local
    /// nu_b     rheoApparentViscosity    on the SAME formula, so a wall face
    ///                                   is not the owner cell's viscosity
    /// ```
    ///
    /// Called once per outer iteration, BEFORE [`Self::update_viscosity`],
    /// which is what makes §38.5(iv)'s relaxation a fixed-point iteration
    /// nested inside SIMPLE rather than a second inner loop.
    pub fn update_rheology(&mut self, gpu: &Gpu, u: &GpuVectorField) -> Result<()> {
        let Some(rheok) = self.rheok.as_ref() else {
            return Ok(());
        };
        let m = self.m;
        let (n, nbf) = (m.n_cells, m.n_boundary_faces);
        let kin = self.ctrl.rheology.kinematic();

        {
            let Self { fvk, grad_u, .. } = self;
            fv::fvc_grad_vector(gpu, fvk, grad_u, u, m)?;
        }
        rheology::strain_rate_mag(gpu, rheok, &mut self.gdot, &self.grad_u, n)?;

        // The boundary strain rate is taken from the CURRENT `gdot` field, so
        // it has to be read before the cell viscosity overwrites nothing -
        // they are separate buffers, but the ORDER still matters for the
        // cyclic branch, which falls back to the owner cell's `gdot`.
        rheology::strain_rate_boundary(gpu, rheok, &mut self.b_gdot, &u.f, &u.bf, &self.gdot, m)?;

        rheology::apparent_viscosity_field(gpu, rheok, &mut self.nu_lam, &self.gdot, &kin, n)?;
        rheology::apparent_viscosity_field(
            gpu,
            rheok,
            &mut self.b_nu_lam,
            &self.b_gdot,
            &kin,
            nbf,
        )
    }

    /// `nu_eff = nu_lam + nu_t`, its face product `nu_eff_f·|Sf|`, and - when
    /// asked for - the variable-viscosity stress term.
    ///
    /// `nut` carries its own boundary values (a wall function writes them), so
    /// the boundary half of `nu_eff` is the wall's effective viscosity and the
    /// laplacian's boundary coefficient is the wall shear stress the wall
    /// function asked for.
    ///
    /// `nu_lam` used to be the scalar `ctrl.nu` and became a field in
    /// SPEC-LIT §38.5(i). The addition is deliberately the same one in the
    /// same order - `a[i] + b[i]` against `b[i] + c` with every `b[i] == c` -
    /// so a Newtonian case is bit-for-bit what it was.
    pub fn update_viscosity(
        &mut self,
        gpu: &Gpu,
        u: &GpuVectorField,
        nut: &GpuScalarField,
    ) -> Result<()> {
        let m = self.m;
        let n = m.n_cells;
        let nif = m.n_internal_faces;
        let nbf = m.n_boundary_faces;

        {
            let Self { mk, nu_eff, nu_lam, b_nu_lam, .. } = self;
            // Over the ghost cells too (SPEC-LIT 139.10): `nut.f` has been
            // exchanged by then, `nu_lam` is written over all of `n_local`,
            // and `interpolate_linear`'s processor faces read `nu_eff.f`'s
            // ghost slots. A whole mesh has no ghosts and `n_local` is `n`.
            launch_add(gpu, &mk.add, &mut nu_eff.f, nu_lam, &nut.f, m.n_local())?;
            launch_add(gpu, &mk.add, &mut nu_eff.bf, b_nu_lam, &nut.bf, nbf)?;
        }

        fv::interpolate_linear(gpu, &self.fvk, &mut self.nu_eff_face, &self.nu_eff, m)?;

        {
            let Self { mk, nu_eff_face, nu_eff_mag_sf, .. } = self;
            launch_mul(gpu, &mk.mul, &mut nu_eff_mag_sf.f, &nu_eff_face.f, &m.mag_sf, nif)?;
            launch_mul(
                gpu,
                &mk.mul,
                &mut nu_eff_mag_sf.bf,
                &nu_eff_face.bf,
                &m.b_mag_sf,
                nbf,
            )?;
        }

        if self.ctrl.variable_viscosity_stress {
            fv::fvc_grad_vector(gpu, &self.fvk, &mut self.grad_u, u, m)?;
            fv::fvc_grad_scalar(gpu, &self.fvk, &mut self.grad_nu, &self.nu_eff, m)?;
            if n > 0 {
                let nl = n as Label;
                let f = self.mk.stress.clone();
                unsafe {
                    gpu.stream()
                        .launch_builder(&f)
                        .arg(&mut self.stress)
                        .arg(&self.grad_u)
                        .arg(&self.grad_nu)
                        .arg(&nl)
                        .launch(cfg_for(n))?;
                }
            }
        }

        Ok(())
    }

    // ---- buoyancy ---------------------------------------------------------

    /// The face body-force flux - §9's `(T_ref/T_f - 1)(g·Sf)` or §121's
    /// `-β(T_f - T_ref)(g·Sf)`, as [`BuoyancyCoeffs::form`] names - from the
    /// interpolated FACE temperature.
    ///
    /// `u` is read only for its `(fr, bc_kind)`, which decide which boundary
    /// faces have a prescribed flux and therefore carry no body force at all -
    /// see `momFluxIsPrescribed` in `cuda/momentum.cu`. A wall takes whatever
    /// force the fluid puts on it; leaving the flux there is what makes a
    /// sealed box drift.
    ///
    /// SPEC-LIT §121.3: the two forms launch DIFFERENT kernels, so the §9
    /// launches below are the very bytes this module shipped before §121
    /// existed.
    pub fn update_buoyancy(
        &mut self,
        gpu: &Gpu,
        t: &GpuScalarField,
        u: &GpuVectorField,
    ) -> Result<()> {
        let m = self.m;
        fv::interpolate_linear(gpu, &self.fvk, &mut self.t_face, t, m)?;

        let g = self.buoyancy.g;
        let t_ref = self.buoyancy.t_ref;

        let nif = m.n_internal_faces;
        let nbf = m.n_boundary_faces;

        match self.buoyancy.form {
            BuoyancyForm::DensityRatio => {
                let t_min = self.buoyancy.t_min;

                if nif > 0 {
                    let nl = nif as Label;
                    let f = self.mk.buoyancy.clone();
                    unsafe {
                        gpu.stream()
                            .launch_builder(&f)
                            .arg(&mut self.phib.f)
                            .arg(&self.t_face.f)
                            .arg(&m.sf)
                            .arg(&g.x)
                            .arg(&g.y)
                            .arg(&g.z)
                            .arg(&t_ref)
                            .arg(&t_min)
                            .arg(&nl)
                            .launch(cfg_for(nif))?;
                    }
                }

                if nbf > 0 {
                    let nl = nbf as Label;
                    let f = self.mk.buoyancy_boundary.clone();
                    unsafe {
                        gpu.stream()
                            .launch_builder(&f)
                            .arg(&mut self.phib.bf)
                            .arg(&self.t_face.bf)
                            .arg(&m.b_sf)
                            .arg(&m.b_kind)
                            .arg(&u.fr)
                            .arg(&u.bc_kind)
                            .arg(&g.x)
                            .arg(&g.y)
                            .arg(&g.z)
                            .arg(&t_ref)
                            .arg(&t_min)
                            .arg(&nl)
                            .launch(cfg_for(nbf))?;
                    }
                }
            }
            BuoyancyForm::Boussinesq { beta } => {
                if nif > 0 {
                    let nl = nif as Label;
                    let f = self.mk.boussinesq.clone();
                    unsafe {
                        gpu.stream()
                            .launch_builder(&f)
                            .arg(&mut self.phib.f)
                            .arg(&self.t_face.f)
                            .arg(&m.sf)
                            .arg(&g.x)
                            .arg(&g.y)
                            .arg(&g.z)
                            .arg(&t_ref)
                            .arg(&beta)
                            .arg(&nl)
                            .launch(cfg_for(nif))?;
                    }
                }

                if nbf > 0 {
                    let nl = nbf as Label;
                    let f = self.mk.boussinesq_boundary.clone();
                    unsafe {
                        gpu.stream()
                            .launch_builder(&f)
                            .arg(&mut self.phib.bf)
                            .arg(&self.t_face.bf)
                            .arg(&m.b_sf)
                            .arg(&m.b_kind)
                            .arg(&u.fr)
                            .arg(&u.bc_kind)
                            .arg(&g.x)
                            .arg(&g.y)
                            .arg(&g.z)
                            .arg(&t_ref)
                            .arg(&beta)
                            .arg(&nl)
                            .launch(cfg_for(nbf))?;
                    }
                }
            }
        }

        Ok(())
    }

    // ---- the face force ---------------------------------------------------

    pub fn update_p_gradient(&mut self, gpu: &Gpu, p: &GpuScalarField) -> Result<()> {
        fv::fvc_grad_scalar(gpu, &self.fvk, &mut self.grad_p, p, self.m)
    }

    /// `|Sf|·snGrad(p)`, the face force flux `b_f·Sf - |Sf|·snGrad(p)`, and
    /// the cell force `reconstruct` gives back from it.
    ///
    /// The pressure gradient is taken as a FACE difference and only then
    /// reconstructed. Taking `grad p` on cells and interpolating it would
    /// reintroduce the collocated checkerboard mode Rhie and Chow removed; a
    /// hydrostatic case would then grow a sawtooth pressure field that still
    /// looks smooth in a contour plot because the sawtooth is exactly the mode
    /// a cell-centred gradient cannot see.
    ///
    /// The correction is deliberately built out of the same
    /// [`fv::sn_grad_flux`] the pressure laplacian is written against, so
    /// hydrostatic balance is exact face by face rather than merely small.
    pub fn update_force(
        &mut self,
        gpu: &Gpu,
        p: &GpuScalarField,
        u: &GpuVectorField,
    ) -> Result<()> {
        let m = self.m;

        // gamma = 1, so the mesh's own |Sf| is the coefficient and this is
        // exactly |Sf| snGrad(p).
        fv::sn_grad_flux(gpu, &self.fvk, &mut self.sn_grad_p, p, &m.mag_sf, &m.b_mag_sf, m)?;

        if self.ctrl.sn_grad.applies() {
            self.update_p_gradient(gpu, p)?;
            fv::sn_grad_flux_correction(
                gpu,
                &self.fvk,
                &mut self.sn_grad_p,
                p,
                &m.mag_sf,
                &m.b_mag_sf,
                &self.grad_p,
                self.ctrl.sn_grad,
                m,
            )?;
        }

        let nif = m.n_internal_faces;
        if nif > 0 {
            let nl = nif as Label;
            let f = self.mk.force_flux.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.force_flux.f)
                    .arg(&self.phib.f)
                    .arg(&self.sn_grad_p.f)
                    .arg(&nl)
                    .launch(cfg_for(nif))?;
            }
        }

        let nbf = m.n_boundary_faces;
        if nbf > 0 {
            let nl = nbf as Label;
            let f = self.mk.force_flux_boundary.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.force_flux.bf)
                    .arg(&self.phib.bf)
                    .arg(&self.sn_grad_p.bf)
                    .arg(&m.b_kind)
                    .arg(&u.fr)
                    .arg(&u.bc_kind)
                    .arg(&nl)
                    .launch(cfg_for(nbf))?;
            }
        }

        fv::fvc_reconstruct(gpu, &self.fvk, &mut self.force, &self.force_flux, m)
    }

    // ---- assembly and solve ------------------------------------------------

    /// Assemble and solve the three component systems.
    ///
    /// `u` is both the current value the relaxation is measured against and
    /// where the answer lands. The sources are all built first, with `u`
    /// still holding the previous iterate, so the three systems are the three
    /// components of ONE linearisation rather than a Gauss-Seidel sweep over
    /// components.
    pub fn solve(
        &mut self,
        gpu: &Gpu,
        u: &mut GpuVectorField,
        phi: &GpuSurfaceScalarField,
        nut: &GpuScalarField,
    ) -> Result<[SolverPerformance; 3]> {
        self.solve_on(gpu, u, phi, nut, None)
    }

    /// [`Self::solve`] on a moving mesh - SPEC-LIT 105.7. `phi` is the flux
    /// the convective terms read (the relative flux when the mesh moves) and
    /// `ale` the moving mesh whose volume history the time derivative reads in
    /// the conservative form (SPEC-LIT 105.7 says which form reads which).
    /// `None` is [`Self::solve`], launch for launch.
    pub fn solve_on(
        &mut self,
        gpu: &Gpu,
        u: &mut GpuVectorField,
        phi: &GpuSurfaceScalarField,
        nut: &GpuScalarField,
        ale: Option<&AleMesh>,
    ) -> Result<[SolverPerformance; 3]> {
        let m = self.m;
        let n = m.n_cells;
        if n == 0 {
            return Ok([SolverPerformance::default(); 3]);
        }
        self.refuse_crank_nicolson(ale.is_some())?;

        // SPEC-LIT 38: the laminar viscosity first, then nu_eff = nu_lam +
        // nu_t. Under a Newtonian case the first call launches nothing.
        self.update_rheology(gpu, u)?;
        self.update_viscosity(gpu, u, nut)?;
        self.update_div_weights(gpu, u, phi)?;

        let mut perf = [SolverPerformance::default(); 3];

        // `nNonOrthogonalCorrectors` extra passes, each one reassembling
        // against the velocity the last produced so the explicit corrections -
        // the non-orthogonal one of §3.2 and the deferred one of §11.1 - are
        // evaluated at a fresher field (Jasak §3.4.3). Zero means one pass,
        // which is right on an orthogonal mesh and not enough on a skewed one.
        // This loop used to exist for the pressure equation alone.
        for _pass in 0..=self.ctrl.n_non_orth_correctors {
            perf = self.solve_once(gpu, u, phi, ale)?;
        }

        Ok(perf)
    }

    /// Assemble the three component systems WITHOUT solving them.
    ///
    /// `PIMPLE/momentumPredictor no` skips the momentum solve, but not the
    /// assembly: `rAU` is `V/diag` and `H` is `(b - sum_N a_N u_N)/V`, so both
    /// come out of a matrix that has to exist whether or not it was ever
    /// inverted (SPEC-LIT §5.1, §14). The eddy viscosity and the convection
    /// weights are refreshed for the same reason - they are what the matrix is
    /// built from.
    ///
    /// The last component assembled leaves its own coefficients in `self.a`,
    /// which is exactly what [`Momentum::solve`] leaves behind too, so
    /// [`Momentum::rhie_chow`] cannot tell the two paths apart.
    pub fn assemble_only(
        &mut self,
        gpu: &Gpu,
        u: &GpuVectorField,
        phi: &GpuSurfaceScalarField,
        nut: &GpuScalarField,
    ) -> Result<()> {
        self.assemble_only_on(gpu, u, phi, nut, None)
    }

    /// [`Self::assemble_only`] on a moving mesh - see [`Self::solve_on`] for
    /// the two extra arguments.
    pub fn assemble_only_on(
        &mut self,
        gpu: &Gpu,
        u: &GpuVectorField,
        phi: &GpuSurfaceScalarField,
        nut: &GpuScalarField,
        ale: Option<&AleMesh>,
    ) -> Result<()> {
        let n = self.m.n_cells;
        if n == 0 {
            return Ok(());
        }
        self.refuse_crank_nicolson(ale.is_some())?;
        self.update_rheology(gpu, u)?;
        self.update_viscosity(gpu, u, nut)?;
        self.update_div_weights(gpu, u, phi)?;
        for c in 0..3 {
            self.assemble_component(gpu, u, phi, c as Label, ale)?;
        }
        Ok(())
    }

    /// SPEC-LIT 13.1 (T20-TS-02): what a `CrankNicolson` momentum equation
    /// refuses, by name, before its first launch. Nothing under any other
    /// scheme.
    ///
    /// * a relaxation factor other than 1 - [`Self::set_relaxation`] can
    ///   change it after the construction gate saw the case's value;
    /// * a routed (SPMD) component solve - the explicit half of theta reads
    ///   `U^{n-1}` at processor faces, whose halo is not exchanged;
    /// * a moving mesh - the theta weighting is implemented on the
    ///   static-volume equation only.
    fn refuse_crank_nicolson(&self, moving: bool) -> Result<()> {
        if !matches!(self.ddt.scheme, crate::timescheme::DdtScheme::CrankNicolson(_)) {
            return Ok(());
        }
        let alpha = self.ctrl.u_relax;
        if alpha != 1.0 {
            return Err(Error::Config(format!(
                "ddtSchemes named `CrankNicolson` and the momentum equation is \
                 solved with a relaxation factor of {alpha} (SPEC-LIT 13.1). \
                 The relaxation would sit in the slot the theta weighting \
                 needs, and the two cannot be combined. Alternative: a \
                 relaxation factor of 1 for U, or `backward`."
            )));
        }
        if self.route.is_some() {
            return Err(Error::Config(CN_DECOMPOSED_MOMENTUM.to_string()));
        }
        if moving {
            return Err(Error::Config(
                "ddtSchemes named `CrankNicolson` on a moving mesh - the theta \
                 weighting is implemented on the static-volume momentum \
                 equation only, and the moving-mesh ddt reads each level's \
                 own volume (SPEC-LIT 13.1, 105.7). Alternative: `Euler` or \
                 `backward`."
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// One assemble-and-solve pass over the three components.
    fn solve_once(
        &mut self,
        gpu: &Gpu,
        u: &mut GpuVectorField,
        phi: &GpuSurfaceScalarField,
        ale: Option<&AleMesh>,
    ) -> Result<[SolverPerformance; 3]> {
        let m = self.m;

        for c in 0..3 {
            self.assemble_component(gpu, u, phi, c as Label, ale)?;
        }

        // The three go out one after another and are read together, as
        // `ofgpu-vof`'s (SPEC-LIT 113.6). One that had not stopped has left
        // its part of `U` alone and is solved again.
        let mut perf = [SolverPerformance::default(); 3];
        let mut sent = [None; 3];
        for c in 0..3 {
            sent[c] = self.solve_component(gpu, u, c, true, &mut perf[c])?;
        }
        if sent.iter().any(Option::is_some) {
            let ends = self.ws.read_sent(gpu)?;
            for c in 0..3 {
                let Some(s) = &sent[c] else { continue };
                match ends[c].performance(s, &self.ctrl.u_solver, &mut self.ws.ahead)? {
                    Some(p) => perf[c] = p,
                    None => {
                        self.solve_component(gpu, u, c, false, &mut perf[c])?;
                    }
                }
            }
        }

        field_ops::correct_boundary_conditions_vector(gpu, &self.fldk, u, m)?;

        Ok(perf)
    }

    /// Component `c` of [`Self::solve_once`], into `u`. Where it may stay
    /// `unread` and does, what [`SolverWorkspace::read_sent`] then brings is
    /// its end.
    fn solve_component(&mut self, gpu: &Gpu, u: &mut GpuVectorField, c: usize, unread: bool, perf: &mut SolverPerformance) -> Result<Option<Sent>> {
        let m = self.m;
        let n = m.n_cells;
        let cmpt = c as Label;

        // The initial guess is the current component, which is what makes
        // a converged SIMPLE iteration cost one sweep.
        {
            let Self { mk, uc, .. } = self;
            launch_component(gpu, &mk.vec_component, &mut uc.f, &u.f, cmpt, n)?;
        }

        {
            let nl = n as Label;
            let f = self.mk.solve_source.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.a.source)
                    .arg(&self.su)
                    .arg(&self.force)
                    .arg(&m.v)
                    .arg(&cmpt)
                    .arg(&nl)
                    .launch(cfg_for(n))?;
            }
        }

        let Self { mk, solk, uc, a, ws, ctrl, route, .. } = self;
        // SPEC-LIT 13.4: `solvers/U/solver`, honoured. SPEC-LIT 139.3
        // (PAR-10b): `route` is `None` on every path the crate shipped
        // before it; `Some` hands the component system to the route instead -
        // a part's solve, whose residual norms must be the world's.
        *perf = match route {
            Some(r) => r.solve_component(gpu, &mut uc.f, a, m, &ctrl.u_solver)?,
            None => {
                ws.ahead.nth = c;
                // A refined solve is read once a correction (SPEC-LIT 118.4).
                ws.ahead.unread = unread && cfg!(not(feature = "single"));
                let solved = solver::solve(gpu, solk, &mut uc.f, a, m, ws, &ctrl.u_solver);
                ws.ahead.unread = false;
                solved?
            }
        };
        let sent = ws.ahead.sent.take();
        match &sent {
            Some(s) => ws.leave_unread(gpu, s, c, &mut u.f, &uc.f, n)?,
            None => launch_set_component(gpu, &mk.set_component, &mut u.f, &uc.f, cmpt, n)?,
        }
        Ok(sent)
    }

    /// The convection weights, shared by the three components.
    ///
    /// *DESIGN.* A limited scheme (SPEC-LIT §7) forms its ratio `r` from a
    /// scalar, and one matrix cannot carry three different sets of weights.
    /// The sensor used here is `|U|`: it is the one scalar the whole vector
    /// equation agrees on, it is frame-independent, and its extrema are the
    /// extrema a limiter exists to protect. An unlimited scheme reads no field
    /// at all and this costs nothing.
    fn update_div_weights(
        &mut self,
        gpu: &Gpu,
        u: &GpuVectorField,
        phi: &GpuSurfaceScalarField,
    ) -> Result<()> {
        let m = self.m;
        let scheme: fv::DivScheme = self.ctrl.div_scheme.into();

        if scheme.needs_gradient() {
            let n = m.n_cells;
            let nbf = m.n_boundary_faces;
            {
                let Self { mk, u_mag, .. } = self;
                launch_mag(gpu, &mk.mag, &mut u_mag.f, &u.f, n)?;
                launch_mag(gpu, &mk.mag, &mut u_mag.bf, &u.bf, nbf)?;
            }
            fv::fvc_grad_scalar(gpu, &self.fvk, &mut self.grad_u_mag, &self.u_mag, m)?;

            let Self { fvk, w, bw, u_mag, grad_u_mag, .. } = self;
            fv::div_scheme_weights(
                gpu,
                fvk,
                Some(w),
                Some(bw),
                scheme,
                phi,
                u_mag,
                Some(grad_u_mag),
                m,
            )
        } else {
            let Self { fvk, w, bw, u_mag, .. } = self;
            fv::div_scheme_weights(gpu, fvk, Some(w), Some(bw), scheme, phi, u_mag, None, m)
        }
    }

    /// One component's matrix and source.
    ///
    /// ```text
    /// ddt(U) + div(phi, U) - laplacian(nu_eff, U) = force + stress
    /// ```
    ///
    /// with `force` held back until the solve - see the module note on why `H`
    /// must not contain it.
    fn assemble_component(
        &mut self,
        gpu: &Gpu,
        u: &GpuVectorField,
        phi: &GpuSurfaceScalarField,
        cmpt: Label,
        ale: Option<&AleMesh>,
    ) -> Result<()> {
        let m = self.m;
        let n = m.n_cells;

        self.fill_component(gpu, u, cmpt)?;

        self.a.zero(gpu)?;

        // The local step is a property of the flux, not of the component, so
        // it is rebuilt once and the other two components reuse it.
        if cmpt == 0 {
            self.ddt.update_local_step(gpu, phi, m)?;
        }

        // SPEC-LIT 13.1 (T20-TS-02): a `CrankNicolson` ddt is deferred to
        // after the relaxation and the boundary fold, below.
        let crank_nicolson =
            matches!(self.ddt.scheme, crate::timescheme::DdtScheme::CrankNicolson(_));
        {
            // SPEC-LIT 13: the scheme `ddtSchemes` named, applied to the two
            // old levels of THIS component. On a moving mesh (SPEC-LIT 105.7)
            // the conservative form reads each level's own volume; the bounded
            // form keeps the static term, its consistent partner.
            let Self { ddt, a, uc, ctrl, .. } = self;
            match ale {
                // Deferred to after the fold (SPEC-LIT 13.1).
                _ if crank_nicolson => {}
                Some(ale) if !ctrl.bounded_convection => {
                    let c = ddt.state.coeffs(ddt.scheme)?;
                    ale.fvm_ddt(gpu, a, m, &uc.f0, &uc.f00, c, 1.0)?;
                }
                _ => ddt.add(gpu, a, m, &uc.f0, &uc.f00, 1.0)?,
            }
        }
        {
            let Self { fvk, a, uc, .. } = self;
            fv::fvm_div_gauss(gpu, fvk, a, m, phi, &self.w, &self.bw, uc, 1.0)?;
        }

        if self.ctrl.bounded_convection {
            fv::fvm_div_bounded_correction(gpu, &self.fvk, &mut self.a, m, phi, 1.0)?;
        }

        // The explicit half of a deferred-correction scheme (SPEC-LIT §11.1).
        // Without it `Gauss linearUpwind` assembles the pure upwind matrix its
        // weights describe and nothing ever adds the gradient term that makes
        // it second order - which is exactly what this solver used to do, bit
        // for bit identically to `Gauss upwind`.
        //
        // The gradient is of THIS component: the correction is a scalar
        // equation's correction three times over, one per component, which is
        // what SPEC-LIT §11.2's "component j uses column j" says.
        let scheme: fv::DivScheme = self.ctrl.div_scheme.into();
        if scheme.correction().is_some() {
            fv::fvc_grad_scalar_scheme(
                gpu,
                &self.fvk,
                &mut self.grad_uc,
                &self.uc,
                m,
                self.ctrl.grad_scheme,
            )?;
            let Self { fvk, a, grad_uc, .. } = self;
            fv::fvm_div_correction(gpu, fvk, a, m, phi, grad_uc, scheme, 1.0)?;
        }

        {
            let Self { fvk, a, uc, nu_eff_mag_sf, .. } = self;
            fv::fvm_laplacian(
                gpu,
                fvk,
                a,
                m,
                &nu_eff_mag_sf.f,
                &nu_eff_mag_sf.bf,
                uc,
                -1.0,
            )?;
        }

        if self.ctrl.sn_grad.applies() {
            fv::fvc_grad_scalar_scheme(
                gpu,
                &self.fvk,
                &mut self.grad_uc,
                &self.uc,
                m,
                self.ctrl.grad_scheme,
            )?;
            let Self { fvk, a, uc, nu_eff_mag_sf, grad_uc, ctrl, .. } = self;
            fv::fvm_laplacian_non_orth_correction(
                gpu,
                fvk,
                a,
                m,
                &nu_eff_mag_sf.f,
                &nu_eff_mag_sf.bf,
                uc,
                grad_uc,
                ctrl.sn_grad,
                -1.0,
            )?;
        }

        if self.ctrl.variable_viscosity_stress {
            {
                let Self { mk, tmp_cell, stress, .. } = self;
                launch_component(gpu, &mk.vec_component, tmp_cell, stress, cmpt, n)?;
            }
            fv::fvm_su(gpu, &self.fvk, &mut self.a, m, &self.tmp_cell, 1.0)?;
        }

        // SPEC-LIT 18's whole-field registry, in the same place and for the
        // same reason as the zone sources below it. `is_active()` is a host
        // count of registrations, not a test on the data: with nothing
        // registered neither kernel launches and the matrix is bit for bit
        // the matrix of a build without this registry.
        if self.field_sources.is_active() {
            {
                let Self { mk, tmp_cell, field_sources, .. } = self;
                launch_component(gpu, &mk.vec_component, tmp_cell, field_sources.su(), cmpt, n)?;
            }
            fv::fvm_su(gpu, &self.fvk, &mut self.a, m, &self.tmp_cell, 1.0)?;
            // `sp` is the true, non-positive S_p, which is `sign = -1`
            // against `fvm_sp`'s "sign*sp >= 0 stabilises" convention - the
            // same call `energy.rs` makes for the same reason.
            fv::fvm_sp(gpu, &self.fvk, &mut self.a, m, self.field_sources.sp(), -1.0)?;
        }

        // The volumetric sources of SPEC-LIT 18, component by component. Before
        // the relaxation for the same reason every other term is: a source
        // added afterwards would be the only one not relaxed.
        if !self.sources.is_empty() {
            let Self { sources, srck, a, .. } = self;
            sources.apply_component(gpu, srck, a, &m.v, &u.f, cmpt as usize)?;
            sources.flag_constraints(gpu, srck, a)?;
        }

        // Relaxation BEFORE the boundary fold - `ldu_ops::relax` says why - and
        // before the force is added, which changes nothing because the
        // relaxation increment is (diag' - diag)*psi and does not read the
        // source at all.
        let alpha = self.ctrl.u_relax;
        {
            let Self { lduk, a, uc, .. } = self;
            ldu_ops::relax(gpu, lduk, a, m, &uc.f, alpha)?;
        }
        ldu_ops::add_boundary_contributions(gpu, &self.lduk, &mut self.a, m)?;

        // SPEC-LIT 13.1 (T20-TS-02): the `CrankNicolson` ddt on the finished
        // spatial matrix - `apply_theta`, then the Euler-row ddt - after the
        // relaxation and the fold and before the re-pin below. `su` then
        // carries the explicit half `-(1 - theta) M U^{n-1}`.
        if crank_nicolson {
            let Self { ddt, lduk, a, uc, theta_scratch, .. } = self;
            let Some(scratch) = theta_scratch.as_mut() else {
                return Err(Error::Config(
                    "ddtSchemes named `CrankNicolson` but the momentum theta \
                     scratch was never built (SPEC-LIT 13.1); the scheme was \
                     set after Momentum::new"
                        .to_string(),
                ));
            };
            ddt.add_theta_weighted(gpu, lduk, a, m, &uc.f0, &uc.f00, scratch)?;
        }

        // setValues AFTER the fold: a row eliminated before it would have the
        // boundary coefficients added straight back into it.
        if self.sources.has_constraints() {
            ldu_ops::set_values(gpu, &self.lduk, &mut self.a, m)?;
        }

        let Self { mk, su, a, .. } = self;
        launch_set_component(gpu, &mk.set_component, su, &a.source, cmpt, n)
    }

    // ---- Rhie-Chow --------------------------------------------------------

    /// `rAU`, `HbyA`, `rAU_f` and `phi_HbyA` - SPEC-LIT §5.1.
    ///
    /// Must be called with the velocity the momentum solve produced, because
    /// `H` is evaluated at that velocity.
    pub fn rhie_chow(&mut self, gpu: &Gpu, u: &GpuVectorField) -> Result<()> {
        self.rhie_chow_with(gpu, u, None)
    }

    /// SPEC-LIT 139.4: [`Momentum::rhie_chow`] on a part. With `x = Some`:
    /// (1) the per-component copy `launch_component(.. uc.f, u.f ..)` in the
    /// HbyA loop launches over `m.n_local()` instead of `n`, so `amul`'s
    /// coupled faces read the ghost component (the caller has exchanged U's
    /// halo); (2) after the HbyA loop and BEFORE "rAU on faces",
    /// `x.cells(gpu, &mut self.rau)` then `x.cells_vector(gpu, &mut
    /// self.hbya)`. With `None`: exactly today's body.
    pub fn rhie_chow_with(
        &mut self,
        gpu: &Gpu,
        u: &GpuVectorField,
        mut x: Option<&mut dyn FlowExchange>,
    ) -> Result<()> {
        let m = self.m;
        let n = m.n_cells;
        if n == 0 {
            return Ok(());
        }
        let nl = n as Label;
        let comp_n = if x.is_some() { m.n_local() } else { n };

        // ---- rAU, or SIMPLEC's rAtU ---------------------------------------
        if self.ctrl.simplec {
            {
                let Self { lduk, row_sum, ones, a, .. } = self;
                ldu_ops::amul(gpu, lduk, row_sum, ones, a, m)?;
            }
            let floor = self.ctrl.simplec_floor;
            let f = self.mk.ratu.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.rau)
                    .arg(&m.v)
                    .arg(&self.a.diag)
                    .arg(&self.row_sum)
                    .arg(&floor)
                    .arg(&nl)
                    .launch(cfg_for(n))?;
            }
        } else {
            let f = self.mk.rau.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.rau)
                    .arg(&m.v)
                    .arg(&self.a.diag)
                    .arg(&nl)
                    .launch(cfg_for(n))?;
            }
        }

        // ---- HbyA, one component at a time --------------------------------
        for c in 0..3 {
            let cmpt = c as Label;
            {
                let Self { mk, uc, .. } = self;
                launch_component(gpu, &mk.vec_component, &mut uc.f, &u.f, cmpt, comp_n)?;
            }
            {
                let Self { lduk, au, uc, a, .. } = self;
                ldu_ops::amul(gpu, lduk, au, &uc.f, a, m)?;
            }
            let f = self.mk.hbya.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.hbya)
                    .arg(&self.su)
                    .arg(&self.au)
                    .arg(&self.a.diag)
                    .arg(&self.uc.f)
                    .arg(&cmpt)
                    .arg(&nl)
                    .launch(cfg_for(n))?;
            }
        }

        // SPEC-LIT 139.4: a part's coupled faces read `rau` and `hbya` at
        // the halo index, so both cross before the face kernels - `amul`'s
        // `au` above was already assembled from the ghost component.
        if let Some(x) = x.as_deref_mut() {
            x.cells(gpu, &mut self.rau)?;
            x.cells_vector(gpu, &mut self.hbya)?;
        }

        // ---- rAU on faces -------------------------------------------------
        let nif = m.n_internal_faces;
        if nif > 0 {
            let nfl = nif as Label;
            let f = self.mk.face_interp.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.rauf.f)
                    .arg(&self.rau)
                    .arg(&m.weights)
                    .arg(&m.owner)
                    .arg(&m.neighbour)
                    .arg(&nfl)
                    .launch(cfg_for(nif))?;
            }
        }

        let nbf = m.n_boundary_faces;
        if nbf > 0 {
            let nbl = nbf as Label;
            let f = self.mk.face_interp_boundary.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.rauf.bf)
                    .arg(&self.rau)
                    .arg(&m.b_weights)
                    .arg(&m.b_face_cells)
                    .arg(&m.b_nbr_cell)
                    .arg(&m.b_kind)
                    .arg(&nbl)
                    .launch(cfg_for(nbf))?;
            }

            // SPEC-LIT 139.10 (PAR-14): on a decomposed part the processor
            // faces' rAU_f is the WHOLE mesh's interpolation - the part's own
            // `b_weights` is not the whole weight on the non-owning side.
            // BEFORE the `|Sf|` product below, which is the pressure
            // laplacian's coefficient and inherits the fix.
            if m.n_proc_faces > 0 {
                let f = self.mk.face_interp_proc.clone();
                unsafe {
                    gpu.stream()
                        .launch_builder(&f)
                        .arg(&mut self.rauf.bf)
                        .arg(&self.rau)
                        .arg(&m.b_proc)
                        .arg(&m.b_proc_w)
                        .arg(&m.b_face_cells)
                        .arg(&m.b_nbr_cell)
                        .arg(&nbl)
                        .launch(cfg_for(nbf))?;
                }
            }
        }

        {
            let Self { mk, rauf, rauf_mag_sf, .. } = self;
            launch_mul(gpu, &mk.mul, &mut rauf_mag_sf.f, &rauf.f, &m.mag_sf, nif)?;
            launch_mul(gpu, &mk.mul, &mut rauf_mag_sf.bf, &rauf.bf, &m.b_mag_sf, nbf)?;
        }

        // ---- phi_HbyA -----------------------------------------------------
        if nif > 0 {
            let nfl = nif as Label;
            let f = self.mk.phi_hbya.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.phi_hbya.f)
                    .arg(&self.hbya)
                    .arg(&self.rauf.f)
                    .arg(&self.phib.f)
                    .arg(&m.weights)
                    .arg(&m.sf)
                    .arg(&m.owner)
                    .arg(&m.neighbour)
                    .arg(&nfl)
                    .launch(cfg_for(nif))?;
            }
        }

        if nbf > 0 {
            let nbl = nbf as Label;
            let f = self.mk.phi_hbya_boundary.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.phi_hbya.bf)
                    .arg(&self.hbya)
                    .arg(&u.bf)
                    .arg(&self.rau)
                    .arg(&self.phib.bf)
                    .arg(&m.b_sf)
                    .arg(&m.b_weights)
                    .arg(&m.b_face_cells)
                    .arg(&m.b_nbr_cell)
                    .arg(&m.b_kind)
                    .arg(&u.fr)
                    .arg(&u.bc_kind)
                    .arg(&nbl)
                    .launch(cfg_for(nbf))?;
            }

            // SPEC-LIT 139.10 (PAR-14): the processor faces' whole flux,
            // part-oriented - `owns ? v : -v` on momPhiHbyA's body over the
            // whole mesh's cells, weight, area and buoyancy flux.
            if m.n_proc_faces > 0 {
                let f = self.mk.phi_hbya_proc.clone();
                unsafe {
                    gpu.stream()
                        .launch_builder(&f)
                        .arg(&mut self.phi_hbya.bf)
                        .arg(&self.hbya)
                        .arg(&self.rau)
                        .arg(&self.phib.bf)
                        .arg(&m.b_sf)
                        .arg(&m.b_proc)
                        .arg(&m.b_proc_w)
                        .arg(&m.b_face_cells)
                        .arg(&m.b_nbr_cell)
                        .arg(&nbl)
                        .launch(cfg_for(nbf))?;
                }
            }
        }

        Ok(())
    }

    /// `phi = phi_HbyA - rAU_f·|Sf|·snGrad(p)` and `U = HbyA + rAU·force`.
    ///
    /// Call [`Momentum::update_force`] with the solved pressure first; this
    /// uses the `snGrad(p)`, the face force flux and the reconstructed cell
    /// force it left behind.
    ///
    /// The velocity is corrected by the *reconstruction of the same face flux
    /// the pressure equation balanced*, never by a cell-centred `grad p`. That
    /// is what makes the two consistent: when the face body force and the face
    /// pressure difference cancel - hydrostatic equilibrium - the correction is
    /// identically zero and the velocity does not move at all, rather than
    /// moving by whatever a cell-centred gradient failed to see.
    ///
    /// The correction uses the CELL `rAU`, which is the coefficient the
    /// predictor itself used; `momCorrectVelocity` in `cuda/momentum.cu`
    /// explains why the face-weighted alternative leaves a floor under the
    /// momentum residual.
    pub fn correct_flux_and_velocity(
        &mut self,
        gpu: &Gpu,
        u: &mut GpuVectorField,
        phi: &mut GpuSurfaceScalarField,
    ) -> Result<()> {
        let m = self.m;
        let n = m.n_cells;
        let nif = m.n_internal_faces;
        let nbf = m.n_boundary_faces;

        if nif > 0 {
            let nl = nif as Label;
            let f = self.mk.correct_flux.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut phi.f)
                    .arg(&self.phi_hbya.f)
                    .arg(&self.rauf.f)
                    .arg(&self.sn_grad_p.f)
                    .arg(&nl)
                    .launch(cfg_for(nif))?;
            }
        }

        if nbf > 0 {
            let nl = nbf as Label;
            let f = self.mk.correct_flux_boundary.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut phi.bf)
                    .arg(&self.phi_hbya.bf)
                    .arg(&self.rauf.bf)
                    .arg(&self.sn_grad_p.bf)
                    .arg(&m.b_kind)
                    .arg(&u.fr)
                    .arg(&u.bc_kind)
                    .arg(&nl)
                    .launch(cfg_for(nbf))?;
            }
        }

        if n > 0 {
            let nl = n as Label;
            let f = self.mk.correct_velocity.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut u.f)
                    .arg(&self.hbya)
                    .arg(&self.rau)
                    .arg(&self.force)
                    .arg(&nl)
                    .launch(cfg_for(n))?;
            }
        }

        field_ops::correct_boundary_conditions_vector(gpu, &self.fldk, u, m)
    }
}

// ==========================================================================
//  Free launch helpers
//
//  Taken out of `impl` so a caller can hold a `&mut` on one field of `Self`
//  and a `&` on another at the same time. Every one of them guards `n == 0`,
//  because a zero-block grid is an invalid launch configuration and not a
//  no-op.
// ==========================================================================

fn launch_component(
    gpu: &Gpu,
    k: &CudaFunction,
    out: &mut DevBuf<Scalar>,
    src: &DevBuf<Vec3>,
    cmpt: Label,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = k.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(out)
            .arg(src)
            .arg(&cmpt)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

fn launch_set_component(
    gpu: &Gpu,
    k: &CudaFunction,
    out: &mut DevBuf<Vec3>,
    src: &DevBuf<Scalar>,
    cmpt: Label,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = k.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(out)
            .arg(src)
            .arg(&cmpt)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

fn launch_mul(
    gpu: &Gpu,
    k: &CudaFunction,
    out: &mut DevBuf<Scalar>,
    a: &DevBuf<Scalar>,
    b: &DevBuf<Scalar>,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = k.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(out)
            .arg(a)
            .arg(b)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// `out = a + b`, elementwise - SPEC-LIT S38.5(i).
fn launch_add(
    gpu: &Gpu,
    k: &CudaFunction,
    out: &mut DevBuf<Scalar>,
    a: &DevBuf<Scalar>,
    b: &DevBuf<Scalar>,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = k.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(out)
            .arg(a)
            .arg(b)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

fn launch_mag(
    gpu: &Gpu,
    k: &CudaFunction,
    out: &mut DevBuf<Scalar>,
    src: &DevBuf<Vec3>,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = k.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(out)
            .arg(src)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

// ==========================================================================
//  Tests
// ==========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// The check SPEC-LIT §9 states in words, as a number.
    ///
    /// `g = (0, 0, -9.81)`, `T_ref = 293.15`, `T = 1173.15` must give
    /// `b = (0, 0, +7.36)`. If this is negative the plume sinks, and every
    /// picture downstream of it is wrong in a way that still looks like a
    /// plume.
    #[test]
    fn buoyancy_pushes_hot_gas_up() {
        let b = BuoyancyCoeffs {
            g: Vec3::new(0.0, 0.0, -9.81),
            t_ref: 293.15,
            t_min: 1.0,
            form: BuoyancyForm::DensityRatio,
        };

        let hot = b.at(1173.15);
        assert_eq!(hot.x, 0.0);
        assert_eq!(hot.y, 0.0);
        assert!(hot.z > 0.0, "hot gas must accelerate upward, got {hot}");
        assert!(
            (hot.z - 7.36).abs() < 5e-3,
            "SPEC-LIT §9 says +7.36 m/s2, got {}",
            hot.z
        );

        // The exact arithmetic, not the rounded one in the specification.
        let want = -9.81 * (293.15 / 1173.15 - 1.0);
        assert!((hot.z - want).abs() < 1e-12);
    }

    /// At the reference temperature the force is zero EXACTLY, not merely
    /// small - `TRef/TRef - 1` is `0` in floating point too. That is what lets
    /// an isothermal case run through the buoyant solver undisturbed.
    #[test]
    fn buoyancy_vanishes_at_the_reference_temperature() {
        let b = BuoyancyCoeffs {
            g: Vec3::new(0.3, -1.1, -9.81),
            t_ref: 293.15,
            t_min: 1.0,
            form: BuoyancyForm::DensityRatio,
        };
        assert_eq!(b.at(293.15), Vec3::ZERO);
    }

    /// Cold gas sinks, and the magnitude is bounded by `|g|` however cold it
    /// gets - unlike Boussinesq, which is unbounded below.
    #[test]
    fn buoyancy_is_downward_for_cold_gas() {
        let b = BuoyancyCoeffs {
            g: Vec3::new(0.0, 0.0, -9.81),
            t_ref: 293.15,
            t_min: 1.0,
            form: BuoyancyForm::DensityRatio,
        };
        let cold = b.at(200.0);
        assert!(cold.z < 0.0, "cold gas must sink, got {cold}");
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT §121 - the Boussinesq form beside the density ratio
    // ----------------------------------------------------------------------

    /// (121.4): with `beta = 1/T_ref` the two forms differ by exactly the
    /// factor `T/T_ref`, which is the statement that (121.2) is the
    /// first-order expansion of §9's `T_ref/T - 1` about `T_ref`. Checked at
    /// temperatures where `T_ref/T` is a dyadic rational, so the §9 side is
    /// exact and the comparison measures the forms, not the divide.
    #[test]
    fn boussinesq_over_density_ratio_is_t_over_tref_when_beta_is_one_over_tref() {
        let t_ref: Scalar = 300.0;
        let g = Vec3::new(0.3, -1.1, -9.81);
        let ratio = BuoyancyCoeffs {
            g,
            t_ref,
            t_min: 1.0,
            form: BuoyancyForm::DensityRatio,
        };
        let bous = BuoyancyCoeffs {
            g,
            t_ref,
            t_min: 1.0,
            form: BuoyancyForm::Boussinesq { beta: 1.0 / t_ref },
        };

        for t in [75.0, 150.0, 240.0, 480.0, 600.0, 960.0, 1200.0, 2400.0] {
            let br = ratio.at(t);
            let bb = bous.at(t);
            let w = t / t_ref;
            for (q, c) in
                [(bb.x / br.x, "x"), (bb.y / br.y, "y"), (bb.z / br.z, "z")]
            {
                assert!(
                    (q - w).abs() <= 4.0 * Scalar::EPSILON * w,
                    "T = {t}: b_B/b_R in {c} is {q}, T/T_ref says {w}"
                );
            }
        }
    }

    /// At `T = T_ref` the Boussinesq force is zero EXACTLY - (121.2) is then
    /// `-beta·0·g` and nothing rounds it away - so a Boussinesq case at its
    /// reference temperature is as undisturbed as a §9 one.
    #[test]
    fn boussinesq_is_exactly_zero_at_tref() {
        for g in [Vec3::new(0.0, 0.0, -9.81), Vec3::new(0.3, -1.1, -9.81)] {
            for t_ref in [293.15, 300.0] {
                let b = BuoyancyCoeffs {
                    g,
                    t_ref,
                    t_min: 1.0,
                    form: BuoyancyForm::Boussinesq { beta: 3e-3 },
                };
                assert_eq!(b.at(t_ref), Vec3::ZERO);
            }
        }
    }

    /// The sign and the size of (121.2) under earth gravity: hot rises, cold
    /// sinks, and the magnitude is `|g_z|·β·ΔT` - here air's `3.4e-3 /K`
    /// (`1/T_ref` at 293 K; water at 20 °C is about `2.1e-4 /K`) against a
    /// 10 K rise.
    #[test]
    fn boussinesq_hot_cell_accelerates_up() {
        let b = BuoyancyCoeffs {
            g: Vec3::new(0.0, 0.0, -9.81),
            t_ref: 293.15,
            t_min: 1.0,
            form: BuoyancyForm::Boussinesq { beta: 3.4e-3 },
        };

        let hot = b.at(303.15);
        assert_eq!(hot.x, 0.0);
        assert_eq!(hot.y, 0.0);
        assert!(hot.z > 0.0, "hot fluid must accelerate upward, got {hot}");
        let want = 9.81 * 3.4e-3 * (303.15 - 293.15);
        assert!(
            (hot.z - want).abs() <= 1e-12 * hot.z,
            "b_z = {}, |g_z|·beta·dT says {want}",
            hot.z
        );

        let cold = b.at(283.15);
        assert!(cold.z < 0.0, "cold fluid must sink, got {cold}");
    }

    /// SPEC-LIT §121.7's validity guard: `delta_B` of 0.099 passes; the same
    /// past the limit is refused from EITHER side of `T_ref`, a NaN
    /// temperature is refused, the density ratio is never refused, and
    /// `-permissive` turns the refusal into a warning.
    #[test]
    // f32 (VAL-81): the departure reads 0.0990000047 against an exact 0.099
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn boussinesq_validity_guard_fires_above_0_1() {
        let guard = crate::io::contract::permissive_test_guard();
        crate::io::contract::reset_warnings();
        let setting = "constant/physicalProperties: beta";
        let b = BuoyancyCoeffs {
            g: Vec3::new(0.0, 0.0, -9.81),
            t_ref: 300.0,
            t_min: 1.0,
            form: BuoyancyForm::Boussinesq { beta: 1e-3 },
        };

        // delta_B = 1e-3 * 99 = 0.099: inside.
        let ok = b.check_boussinesq_validity(setting, [300.0, 399.0]).is_ok();
        assert!(ok, "delta_B = 0.099 is inside the 0.1 limit");
        let d = b.boussinesq_departure([300.0, 399.0]).expect("boussinesq has a departure");
        assert!(
            (d - 0.099).abs() < 1e-12 && d > 0.0989 && d < 0.0991,
            "the departure is {d}, (121.8) says 0.099"
        );

        // Hot side: 1e-3 * 101 = 0.101, refused, naming the key and the limit.
        let e = b
            .check_boussinesq_validity(setting, [300.0, 401.0])
            .expect_err("0.101 is past the limit");
        let m = format!("{e}");
        assert!(m.contains(setting), "{m}");
        assert!(m.contains("0.1"), "{m}");
        assert!(m.contains("beta"), "{m}");

        // Cold side: |199 - 300| = 101 is the same refusal.
        assert!(b.check_boussinesq_validity(setting, [199.0, 300.0]).is_err());

        // A NaN temperature is refused, not skipped by max().
        assert!(b.check_boussinesq_validity(setting, [300.0, Scalar::NAN]).is_err());
        assert!(b.boussinesq_departure([300.0, Scalar::NAN]).unwrap().is_nan());

        // The density ratio is never refused, and has no departure at all.
        let r = BuoyancyCoeffs { form: BuoyancyForm::DensityRatio, ..b };
        assert!(r.check_boussinesq_validity(setting, [1000.0]).is_ok());
        assert!(r.boussinesq_departure([1000.0]).is_none());

        // -permissive: the same case warns once and runs.
        crate::io::contract::set_permissive(true);
        assert!(b.check_boussinesq_validity(setting, [300.0, 401.0]).is_ok());
        crate::io::contract::set_permissive(false);
        assert!(
            crate::io::contract::warned(setting),
            "-permissive must have warned about {setting}"
        );
        drop(guard);
    }

    /// SPEC-LIT §121.7's lowering table through the OpenFOAM dictionary
    /// route: `from_case` reads `buoyancy` and `beta` out of the SAME file
    /// it reads `TRef` from, and refuses the three bad rows by name.
    #[test]
    fn the_dictionary_route_reads_buoyancy_and_beta() {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let from_props = |body: &str| -> crate::error::Result<BuoyancyCoeffs> {
            let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "momentum_bous_dict_{}_{n}",
                std::process::id()
            ));
            std::fs::create_dir_all(dir.join("constant")).expect("mkdir");
            std::fs::write(dir.join("constant").join("physicalProperties"), body)
                .expect("write physicalProperties");
            let c = BuoyancyCoeffs::from_case(&dir);
            let _ = std::fs::remove_dir_all(&dir);
            c
        };

        // (a) the full boussinesq row: the dimensioned scalar is read by its
        // LAST token, exactly as `FoamDict::scalar` reads every other one.
        let c = from_props(
            "nu              [0 2 -1 0 0 0 0] 1.5e-05;\n\
             TRef            300;\n\
             buoyancy        boussinesq;\n\
             beta            [0 0 0 -1 0 0 0] 3.4e-3;\n",
        )
        .expect("the full boussinesq row reads");
        assert_eq!(c.form, BuoyancyForm::Boussinesq { beta: 3.4e-3 as Scalar });

        // (b) boussinesq without beta: refused, naming the beta key.
        let e = from_props(
            "TRef            300;\n\
             buoyancy        boussinesq;\n",
        )
        .expect_err("boussinesq without beta is refused");
        let m = format!("{e}");
        assert!(m.contains("beta"), "{m}");

        // (c) beta under the default density ratio: refused, nothing reads it.
        let e = from_props(
            "TRef            300;\n\
             beta            [0 0 0 -1 0 0 0] 3.4e-3;\n",
        )
        .expect_err("beta under densityRatio is refused");
        let m = format!("{e}");
        assert!(m.contains("beta"), "{m}");
        assert!(m.contains("densityRatio"), "{m}");

        // (d) an unknown spelling names the key and BOTH spellings.
        let e = from_props(
            "TRef            300;\n\
             buoyancy        banana;\n",
        )
        .expect_err("an unknown form is refused");
        let m = format!("{e}");
        assert!(m.contains("buoyancy"), "{m}");
        assert!(m.contains("densityRatio"), "{m}");
        assert!(m.contains("boussinesq"), "{m}");

        // (e) neither key: the density ratio, unchanged.
        let c = from_props("TRef            300;\n").expect("no keys reads");
        assert_eq!(c.form, BuoyancyForm::DensityRatio);
    }

    /// A corrupted zero must not produce an infinite force.
    #[test]
    fn the_temperature_floor_keeps_the_force_finite() {
        let b = BuoyancyCoeffs::default();
        assert!(b.at(0.0).z.is_finite());
        assert!(b.at(-5.0).z.is_finite());
    }

    #[test]
    fn gravity_parses_out_of_a_dimensioned_entry() {
        let v = parse_vector("[0 1 -2 0 0 0 0] (0 0 -9.81)").expect("a vector");
        assert_eq!(v, Vec3::new(0.0, 0.0, -9.81));

        let v = parse_vector("(1 2 3)").expect("a vector");
        assert_eq!(v, Vec3::new(1.0, 2.0, 3.0));

        assert!(parse_vector("[0 1 -2 0 0 0 0]").is_none());
        assert!(parse_vector("(1 2)").is_none());
        assert!(parse_vector("(1 2 3 4)").is_none());
    }

    #[test]
    fn a_relaxation_factor_outside_the_valid_range_is_refused() {
        let bad = MomentumControls { u_relax: 0.0, ..MomentumControls::default() };
        assert!(bad.validate().is_err());

        let bad = MomentumControls { u_relax: 1.5, ..MomentumControls::default() };
        assert!(bad.validate().is_err());

        assert!(MomentumControls::default().validate().is_ok());
    }

    #[test]
    fn steady_state_drops_the_time_derivative() {
        let c = MomentumControls { steady: true, delta_t: 0.1, ..Default::default() };
        assert_eq!(c.r_delta_t(), 0.0);

        let c = MomentumControls { steady: false, delta_t: 0.1, ..Default::default() };
        assert!((c.r_delta_t() - 10.0).abs() < 1e-12);
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT §38.5(i) - the laminar viscosity became a field
    // ----------------------------------------------------------------------

    /// **The regression gate of SPEC-LIT §38.8.**
    ///
    /// `nu_eff = nu + nu_t` used to be `momAddConst(out, nut, nu)` with a
    /// scalar `nu`. §38 makes `nu` a device buffer, and the entire claim that
    /// a Newtonian case keeps every measurement this project has recorded
    /// rests on the two being the same IEEE-754 addition: `a[i] + b[i]` with
    /// every `a[i]` exactly the old scalar is bitwise `b[i] + c`.
    ///
    /// That is an obvious claim and this test exists because obvious claims
    /// about floating point are how a default moves silently. Both kernels
    /// are launched on the same input and the results compared BIT FOR BIT,
    /// not to a tolerance - a tolerance here would pass for a formula that
    /// had genuinely changed.
    #[test]
    fn the_uniform_buffer_is_the_scalar_bitwise() {
        let Some(gpu) = Gpu::new(0).ok() else { return };
        let k = KernelSet::new(&gpu, crate::kernels::MOMENTUM).expect("the momentum module");
        let add = k.func("momAdd").expect("momAdd");
        let add_const = k.func("momAddConst").expect("momAddConst - see cuda/momentum.cu");

        // A `nu_t` field with the awkward magnitudes a real one has: many
        // orders below `nu`, comparable to it, and far above it, plus the
        // exact zero a laminar cell carries.
        let n = 4096usize;
        let mut nut: Vec<Scalar> = Vec::with_capacity(n);
        for i in 0..n {
            let x = i as Scalar / n as Scalar;
            nut.push(match i % 4 {
                0 => 0.0,
                1 => 1e-12 * (1.0 + x),
                2 => 1.7e-5 * (0.3 + x),
                _ => 1.3e-2 * (1.0 + 7.0 * x),
            });
        }
        let d_nut = gpu.upload(&nut).expect("upload");

        for nu in [1e-5 as Scalar, 1.5e-5, 1.002e-3, 0.0, 7.0] {
            let d_nu_lam = gpu.upload(&vec![nu; n]).expect("upload");

            let mut a = gpu.zeros::<Scalar>(n).expect("alloc");
            let mut b = gpu.zeros::<Scalar>(n).expect("alloc");
            let nl = n as Label;

            unsafe {
                gpu.stream()
                    .launch_builder(&add)
                    .arg(&mut a)
                    .arg(&d_nu_lam)
                    .arg(&d_nut)
                    .arg(&nl)
                    .launch(cfg_for(n))
                    .expect("momAdd");
                gpu.stream()
                    .launch_builder(&add_const)
                    .arg(&mut b)
                    .arg(&d_nut)
                    .arg(&nu)
                    .arg(&nl)
                    .launch(cfg_for(n))
                    .expect("momAddConst");
            }
            gpu.sync().expect("sync");

            let ga = gpu.download(&a).expect("download");
            let gb = gpu.download(&b).expect("download");
            for i in 0..n {
                assert_eq!(
                    ga[i].to_bits(),
                    gb[i].to_bits(),
                    "nu = {nu}, nu_t = {}: the field form gave {} and the scalar \
                     form {} - SPEC-LIT 38.5(i)'s bit-identity does not hold",
                    nut[i],
                    ga[i],
                    gb[i]
                );
            }
        }
    }

    /// SPEC-LIT §38.5(ii)'s §13.4 refusal: a non-Newtonian model with the
    /// variable-viscosity stress term switched off is an ERROR naming both,
    /// because dropping `div(nu grad(U)^T)` for a non-uniform `nu` is a
    /// first-order error at every wall.
    #[test]
    fn a_yield_stress_model_without_the_transpose_term_is_refused() {
        use crate::rheology::{RheologyCoeffs, RheologyModel};

        let rheology = RheologyCoeffs {
            model: RheologyModel::HerschelBulkley,
            rho: 1000.0,
            tau0: 2.0,
            k: 0.35,
            n: 0.6,
            m_reg: 1000.0,
            ..RheologyCoeffs::default()
        };

        // With the term on, it is a legal case.
        let ok = MomentumControls {
            rheology,
            variable_viscosity_stress: true,
            ..MomentumControls::default()
        };
        ok.validate().expect("HerschelBulkley with the stress term on is legal");

        let bad = MomentumControls { variable_viscosity_stress: false, ..ok };
        let e = bad.validate().expect_err("with it off it must be refused");
        let msg = e.to_string();
        assert!(msg.contains("HerschelBulkley"), "{msg}");
        assert!(msg.contains("Newtonian"), "the message must name the way out: {msg}");
        assert!(msg.contains("38.5"), "the message must cite the section: {msg}");

        // And a NEWTONIAN case may still switch it off - it is identically
        // zero there, which is exactly why the refusal is model-conditional.
        let newtonian = MomentumControls {
            variable_viscosity_stress: false,
            ..MomentumControls::default()
        };
        newtonian.validate().expect("a uniform viscosity has no transpose term to lose");
    }

    /// SPEC-LIT §100.14: the laminar viscosity written from the host reaches
    /// `nu_eff` to the bit; a wrong length and a rheology model are refused.
    #[test]
    fn the_laminar_viscosity_is_written_and_a_rheology_model_refuses_it() {
        use crate::rheology::{RheologyCoeffs, RheologyModel};
        let Some(gpu) = Gpu::new(0).ok() else { return };
        let (mut hm, points, faces) =
            crate::mesh::topology::tests::box_mesh([3, 3, 3], crate::Vec3::new(0.1, 0.1, 0.1));
        hm.compute_geometry(&points, &faces).expect("box geometry");
        hm.build_cell_face_maps();
        let m = crate::GpuMesh::upload(&gpu, &hm).expect("upload");
        let mut mom = Momentum::new(&gpu, &m, MomentumControls::default(), BuoyancyCoeffs::default())
            .expect("a Newtonian equation");
        let nu: Vec<Scalar> = (0..hm.n_cells).map(|i| 1.0e-3 * (1.0 + i as Scalar)).collect();
        let b_nu: Vec<Scalar> = vec![0.25; hm.n_boundary_faces];
        mom.set_laminar_viscosity(&gpu, &nu, &b_nu).expect("a Newtonian equation takes it");
        let u = GpuVectorField::zeros(&gpu, &m, "U").expect("U");
        let nut = GpuScalarField::zeros(&gpu, &m, "nut").expect("nut");
        mom.update_viscosity(&gpu, &u, &nut).expect("update_viscosity");
        assert_eq!(gpu.download(&mom.nu_eff.f).unwrap(), nu, "nu_eff = nu_lam + 0");
        assert_eq!(gpu.download(&mom.nu_eff.bf).unwrap(), b_nu);

        let e = mom.set_laminar_viscosity(&gpu, &nu[1..], &b_nu).unwrap_err().to_string();
        println!("{e}");
        assert!(e.contains("set_laminar_viscosity") && e.contains("SPEC-LIT 100.14"), "{e}");
        let rheology = RheologyCoeffs {
            model: RheologyModel::HerschelBulkley,
            rho: 1000.0,
            tau0: 2.0,
            k: 0.35,
            n: 0.6,
            m_reg: 1000.0,
            ..RheologyCoeffs::default()
        };
        let ctrl = MomentumControls { rheology, ..MomentumControls::default() };
        let mut hb = Momentum::new(&gpu, &m, ctrl, BuoyancyCoeffs::default()).expect("Herschel-Bulkley");
        let e = hb.set_laminar_viscosity(&gpu, &nu, &b_nu).unwrap_err().to_string();
        println!("{e}");
        assert!(e.contains("HerschelBulkley") && e.contains("SPEC-LIT 100.14"), "{e}");
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT 13.1 (T20-TS-02): CrankNicolson on the momentum equation
    // ----------------------------------------------------------------------

    /// One-dimensional slab: `n` cells along `x`, patches 0 and 1 the two
    /// ends, patches 2-5 empty (a copy of `scalar_transport`'s test slab).
    fn shear_slab(n: usize, h: Scalar) -> crate::mesh::HostMesh {
        use crate::mesh::PatchKind;
        let (mut m, points, faces) =
            crate::mesh::topology::tests::box_mesh([n, 1, 1], crate::Vec3::new(h, h, h));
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

    const SHEAR_N: usize = 20;
    const SHEAR_H: Scalar = 0.05;
    const SHEAR_NU: Scalar = 1.0e-2;
    const SHEAR_DT: Scalar = 0.5;

    /// T-M1's controls under the named scheme.
    fn shear_controls(ddt: crate::timescheme::DdtScheme) -> MomentumControls {
        MomentumControls {
            nu: SHEAR_NU,
            u_relax: 1.0,
            ddt,
            steady: false,
            delta_t: SHEAR_DT,
            div_scheme: DivScheme::Upwind,
            bounded_convection: false,
            sn_grad: SnGradScheme::Uncorrected,
            variable_viscosity_stress: false,
            u_solver: SolverControls {
                tolerance: 1e-14,
                rel_tol: 0.0,
                max_iter: 500,
                check_interval: 1,
                ..SolverControls::default()
            },
            ..MomentumControls::default()
        }
    }

    /// `U = (0, sin(pi x/L), 0)` with `U = 0` fixed at both ends, `phi = 0`
    /// and `nut = 0`, the boundary faces evaluated once.
    fn shear_fields(
        g: &Gpu,
        hm: &crate::mesh::HostMesh,
        m: &GpuMesh,
    ) -> Result<(GpuVectorField, GpuSurfaceScalarField, GpuScalarField, Vec<f64>)> {
        let l = f64::from(SHEAR_N as Scalar * SHEAR_H);
        let s: Vec<f64> = (0..SHEAR_N)
            .map(|i| {
                let x = f64::from((i as Scalar + 0.5) * SHEAR_H);
                (std::f64::consts::PI * x / l).sin()
            })
            .collect();
        let mut u = GpuVectorField::zeros(g, m, "U")?;
        let u0: Vec<Vec3> = s.iter().map(|&v| Vec3::new(0.0, v as Scalar, 0.0)).collect();
        g.write(&mut u.f, &u0)?;
        let nbf = hm.n_boundary_faces;
        let mut kind = vec![crate::field::BcKind::Empty as Label; nbf];
        let mut fr = vec![0.0 as Scalar; nbf];
        for p in hm.patches.iter().take(2) {
            for k in 0..p.size {
                kind[p.start + k] = crate::field::BcKind::FixedValue as Label;
                fr[p.start + k] = 1.0;
            }
        }
        g.write(&mut u.bc_kind, &kind)?;
        g.write(&mut u.fr, &fr)?;
        g.write(&mut u.ref_value, &vec![Vec3::ZERO; nbf])?;
        let fldk = FieldKernels::new(g)?;
        field_ops::correct_boundary_conditions_vector(g, &fldk, &mut u, m)?;
        let phi = GpuSurfaceScalarField::zeros(g, m, "phi")?;
        let nut = GpuScalarField::zeros(g, m, "nut")?;
        Ok((u, phi, nut, s))
    }

    /// **T20-TS-02 (T-M1).** `CrankNicolson 0.5` on the momentum equation
    /// weights the viscous operator by theta (SPEC-LIT 13.1): a sine shear
    /// profile decays by `((1 - mu/2)/(1 + mu/2))^k`, not by the Euler row's
    /// `(1/(1 + mu))^k` it took while `Momentum` never called `apply_theta`.
    #[test]
    fn crank_nicolson_weights_the_viscous_operator_by_theta_on_a_shear_slab() -> Result<()> {
        let Some(g) = Gpu::new(0).ok() else { return Ok(()) };
        let hm = shear_slab(SHEAR_N, SHEAR_H);
        let m = GpuMesh::upload(&g, &hm)?;
        let cn = crate::timescheme::DdtScheme::CrankNicolson(0.5);
        let mut mom = Momentum::new(&g, &m, shear_controls(cn), BuoyancyCoeffs::default())?;
        let (mut u, phi, nut, s) = shear_fields(&g, &hm, &m)?;
        let fldk = FieldKernels::new(&g)?;
        for _ in 0..10 {
            field_ops::advance_time_levels_vector(&g, &fldk, &mut u)?;
            mom.solve(&g, &mut u, &phi, &nut)?;
        }

        let l = f64::from(SHEAR_N as Scalar * SHEAR_H);
        let h = f64::from(SHEAR_H);
        let theta = std::f64::consts::PI * h / l;
        let kappa = (2.0 - 2.0 * theta.cos()) / (h * h);
        let mu = f64::from(SHEAR_NU) * kappa * f64::from(SHEAR_DT);
        let crank = ((1.0 - 0.5 * mu) / (1.0 + 0.5 * mu)).powi(10);
        let euler = (1.0 / (1.0 + mu)).powi(10);
        if !cfg!(feature = "single") {
            for (got, want, what) in [
                (kappa, 9.8493275238897819, "kappa"),
                (mu, 0.049246637619448912, "mu"),
                (crank, 0.61105644596444753, "CN decay"),
                (euler, 0.61833543932214663, "Euler decay"),
            ] {
                assert!((got - want).abs() < 1e-12, "{what}: {got} against the supervisor's {want}");
            }
        }
        assert!((crank - euler).abs() > 1.0e6 * 1.0e-9, "CN {crank} and Euler {euler} do not separate");

        let got = g.download(&u.f)?;
        for (i, v) in got.iter().take(SHEAR_N).enumerate() {
            let want = crank * s[i];
            let y = f64::from(v.y);
            assert!(
                (y - want).abs() < crate::precision::roundoff_tol(1e-9) * (1.0 + want.abs()),
                "cell {i}: U_y = {y}, the CN decay {crank} says {want} (Euler says {})",
                euler * s[i]
            );
            for (c, w) in [("x", v.x), ("z", v.z)] {
                assert!(
                    f64::from(w).abs() <= crate::precision::roundoff_tol(1e-12),
                    "cell {i}: U_{c} = {w} left zero"
                );
            }
        }
        Ok(())
    }

    /// A route that is never asked to solve: the refusal under test is made
    /// before any component system is handed to it.
    struct NeverRouted;

    impl ComponentRoute for NeverRouted {
        fn solve_component(
            &mut self,
            _: &Gpu,
            _: &mut DevBuf<Scalar>,
            _: &GpuLduMatrix,
            _: &GpuMesh,
            _: &SolverControls,
        ) -> Result<SolverPerformance> {
            unreachable!()
        }
    }

    /// **T20-TS-02 (T-M2).** What a `CrankNicolson` momentum equation cannot
    /// theta-weight is refused by name at the solve (SPEC-LIT 13.1): a
    /// relaxation factor other than 1 set after construction, and a routed
    /// component solve. The refusal is CN-only: Euler at 0.7 still solves.
    #[test]
    fn crank_nicolson_on_momentum_refuses_what_it_cannot_weight() -> Result<()> {
        let Some(g) = Gpu::new(0).ok() else { return Ok(()) };
        let hm = shear_slab(SHEAR_N, SHEAR_H);
        let m = GpuMesh::upload(&g, &hm)?;
        let cn = crate::timescheme::DdtScheme::CrankNicolson(0.5);
        let (mut u, phi, nut, _) = shear_fields(&g, &hm, &m)?;

        // (a) a relaxation factor of 0.7, at the solve and at the assembly.
        let mut mom = Momentum::new(&g, &m, shear_controls(cn), BuoyancyCoeffs::default())?;
        mom.set_relaxation(0.7)?;
        let e1 = mom.solve(&g, &mut u, &phi, &nut).expect_err("CN at 0.7 must be refused").to_string();
        let e2 = mom.assemble_only(&g, &u, &phi, &nut).expect_err("and so must its assembly").to_string();
        for e in [&e1, &e2] {
            println!("{e}");
            assert!(e.contains("CrankNicolson") && e.contains("0.7") && e.contains("13.1"), "{e}");
            assert!(!e.contains("  "), "double space in: {e}");
        }

        // (b) a routed (decomposed) component solve.
        let mut mom = Momentum::new(&g, &m, shear_controls(cn), BuoyancyCoeffs::default())?;
        mom.set_route(Some(Box::new(NeverRouted)));
        let e = mom.solve(&g, &mut u, &phi, &nut).expect_err("a routed CN solve must be refused").to_string();
        println!("{e}");
        assert!(e.starts_with("distflow: ") && e.contains("CrankNicolson"), "{e}");
        assert!(!e.contains("  "), "double space in: {e}");

        // (c) control: the refusal is CN-only.
        let eu = crate::timescheme::DdtScheme::Euler;
        let mut mom = Momentum::new(&g, &m, shear_controls(eu), BuoyancyCoeffs::default())?;
        mom.set_relaxation(0.7)?;
        mom.solve(&g, &mut u, &phi, &nut).expect("Euler at 0.7 solves");
        Ok(())
    }
}
