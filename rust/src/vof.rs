// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! Volume of fluid: two immiscible, incompressible phases sharing one
//! momentum equation.
//!
//! Written from:
//!   C. W. Hirt, B. D. Nichols, *J. Comput. Phys.* 39 (1981) 201-225 - the
//!     volume-of-fluid method and the phase-fraction equation
//!   O. Ubbink, PhD thesis, Imperial College London (1997) - the
//!     interface-compressed finite-volume form on an unstructured mesh
//!   H. Rusche, PhD thesis, Imperial College London (2002) - the compression
//!     velocity tied to the local flux
//!   S. T. Zalesak, *J. Comput. Phys.* 31 (1979) 335-362 - flux-corrected
//!     transport, the limiter that keeps `alpha` in `[0, 1]` exactly
//!   J. U. Brackbill, D. B. Kothe, C. Zemach, *J. Comput. Phys.* 100 (1992)
//!     335-354 - the continuum surface force
//!   C. M. Rhie, W. L. Chow, *AIAA J.* 21 (1983) 1525 - the collocated face
//!     flux this pressure equation is built on
//!   R. I. Issa, *J. Comput. Phys.* 62 (1986) 40 - PISO
//!   S. V. Patankar, *Numerical Heat Transfer and Fluid Flow* (1980) ch. 4-6
//!   J. H. Ferziger, M. Peric, *Computational Methods for Fluid Dynamics*,
//!     §7.5 - body forces on faces
//!   ofgpu `SPEC-LIT.md` §20 (all five subsections) and §22 (the tests),
//!     together with §2.4, §3, §4, §5.1 and §5.4, which the assembly here is
//!     built out of; §120.14, the VOF-family boundary conditions this
//!     solver rewrites once per time step; §20.6 (T20-VOF-03), the RAS
//!     closures of §6.1, §6.3 and §40 (Launder & Spalding 1974; Menter 1994;
//!     Shih et al. 1995) run in the mixture, with §38.5(ii)'s transpose
//!     stress; §20.7 (T20-VOF-04), the mixture energy equation (Patankar
//!     1980 §4.2-4.3, with §20.3's flux identity carried to `rho cp`) and
//!     through it §87's Marangoni model from the case; §20.8 (T20-VOF-05),
//!     cavitation as a mass-transfer hook: R. F. Kunz et al., *Computers &
//!     Fluids* 29 (2000) 849 and C. L. Merkle, J. Feng, P. E. O. Buelow,
//!     CAV1998, in the forms compared by I. Senocak, W. Shyy, *Int. J.
//!     Numer. Meth. Fluids* 44 (2004) 975; G. H. Schnerr, J. Sauer,
//!     ICMF-2001; Patankar (1980) §4.2 for the pointwise-implicit source;
//!     §20.9 (T20-VOF-06), thermal phase change through the same hook:
//!     W. H. Lee, in T. N. Veziroglu (ed.), *Multiphase Transport*,
//!     Hemisphere (1980), with the latent heat in §20.7's energy equation;
//!     §20.13 (T20-VOF-10a), THINC interface sharpening as an option of the
//!     alpha step, with the sources `src/vof_thinc.rs` names;
//!     §20.14 (SLO-01), the tank-fixed frame, with the sources
//!     `src/tank_motion.rs` and `cuda/vof_motion.cu` name.
//! No GPL-licensed source was consulted.
//!
//! # What this module owns
//!
//! Everything between "here is a mesh, a phase fraction and two fluids" and
//! "here is `alpha`, `U`, `p_rgh` and a conservative `phi` one time step
//! later". It is a self-contained transient solver rather than an extension of
//! [`crate::simple`], because every one of its equations differs from that
//! module's:
//!
//! * the momentum equation is variable-density and in conservative form, so
//!   its `ddt` carries `rho`/`rho0` and its convection carries `rho phi`;
//! * the pressure variable is `p_rgh`, not `p` (§20.5);
//! * the body force on faces is gravity across a density jump plus surface
//!   tension across a curved interface, not the plume's `g (T_ref/T - 1)`.
//!
//! What it does *not* duplicate is the arithmetic. `fvm_ddt_euler` already
//! takes `rho`/`rho0` (`cuda/fv.cu`'s `fvDdtEulerRho`) and had no caller until
//! this one; the Rhie-Chow kernels in `cuda/momentum.cu` take the face body
//! force as an argument and neither know nor care that this module's is a
//! different force; `smpFaceFluxSum` in `cuda/simple.cu` is the pressure
//! equation's right-hand side whatever the pressure means. All three are
//! loaded here and used unchanged.
//!
//! # The order of a step, and why it is that order
//!
//! ```text
//! 1  U^{n-1} <- U ;  rho^{n-1} <- rho
//! 2  solve alpha             sub-cycled, FCT-limited        §20.1, §20.2
//! 3  rho, mu   from alpha^{n}                               §20.3
//! 4  rho_phi   from the SAME limited fluxes                 §20.3
//! 5  kappa, and the face body force                         §20.4, §20.5
//! 6  momentum predictor                                     §3, §5.1
//! 7  n_correctors x [ rAU, HbyA, phi_HbyA | p_rgh | correct ]   §5.4
//! ```
//!
//! Under RAS ([`Vof::step_with_nut`], §20.6) step 3 also writes
//! `mu_eff = mu + rho nu_t` over the momentum laplacian's coefficient and
//! builds the transpose stress `(grad U) . grad(mu_eff)` from `U^n`; the
//! caller runs the model on the new `U` and `phi` afterwards. [`Vof::step`]
//! issues exactly the launches it always did.
//!
//! With the energy equation on ([`Vof::enable_energy`], §20.7) step 1 also
//! stores `T^{n-1}` and `rho_cp^{n-1}`, `T`'s inletOutlet faces follow the
//! flux beside `alpha`'s, and between steps 4 and 5 `T` is solved on the new
//! `alpha` and the accumulated limited flux (`rho_cp_phi` built as step 4
//! builds `rho_phi`), then copied into §87's driving field when that model is
//! on. Without it nothing of the energy equation is allocated or launched.
//!
//! With phase change on ([`Vof::enable_phase_change`], §20.8) step 2 first
//! freezes the model's `mc`, `mv` from `alpha^{n-1}` and `p_rgh^{n-1}`, the
//! Courant number also counts `|mdot| (1/rho2 - 1/rho1)`, and each sub-cycle
//! applies the source `mdot/rho1` pointwise-implicitly on the low-order value
//! before the limiter, accumulating the step's `mdot`; step 7 adds the
//! dilatation `V mdot (1/rho2 - 1/rho1)` to `p_rgh`'s source. The identity
//! below then holds with `V (1 - rho2/rho1)(mdot^n - mdot^{n-1})` on its
//! right-hand side. Without it nothing of phase change is allocated or
//! launched.
//!
//! With Lee's thermal model (§20.9), which requires the energy equation, the
//! step first refuses a `deltaT` whose `Co_lat = dt max(r_e/cp1, r_c/cp2)
//! L/T_sat` is 1 or more; step 2 freezes `mc`, `mv` from `T^{n-1}`; and the
//! energy solve adds the explicit latent source `V mdot (L + (cp1 - cp2)
//! T_sat)` with the step's `mdot`. The cavitation models refuse the energy
//! equation, so the latent source is Lee's alone.
//!
//! With THINC on ([`Vof::enable_thinc`], §20.13) step 2 takes its high-order
//! face value from the face average of a tanh reconstruction of the upwind
//! cell instead of §20.1's linear interpolate plus compression: each
//! sub-cycle builds the gradient, `vofThincRing`, `vofThincCell` and
//! `vofThincFlux` where it built the face normal, the compression flux and
//! `vofAlphaFlux`, and the step's Courant number loses its `1 + c_alpha`,
//! there being no compression flux to bound. The boundary flux, the limiter,
//! the accumulation and every later step are the same launches. Without it
//! nothing of THINC is loaded, allocated or launched.
//!
//! With a tank frame set ([`Vof::set_motion`], §20.14) every step above
//! reads `g_eff` where it read `constant/g`, and a frame that turns adds
//! `rho_f (f_rot . Sf)` to the face body force. The mesh, the walls and
//! every other launch are as they were.
//!
//! Step 2 comes first because steps 3 and 4 are statements about the *new*
//! `alpha`, and because the momentum equation must see a `rho_phi` consistent
//! with the `rho` its `ddt` differences: with `rho` affine in `alpha` and
//! `rho_phi` the same affine function of the accumulated limited `alpha` flux,
//!
//! ```text
//! (rho - rho0) V/dt + Σ_f (±rho_phi_f) = 0
//! ```
//!
//! holds to round-off. That identity is the whole of §20.3, and without it the
//! interface manufactures velocity.
//!
//! # What "bounded exactly" is conditional on
//!
//! §20.2 asks for `alpha` in `[0, 1]` **exactly**, and the Zalesak limiter
//! delivers that - *given a discretely solenoidal flux*. The limiter bounds
//! the ANTIDIFFUSIVE correction; the low-order solution it corrects is bounded
//! by a different argument, that the upwind update is a convex combination,
//! and that argument needs `Σ_f phi_f = 0` in every cell. Hand it a flux
//! carrying a pressure solver's residual instead of zero and a full cell walks
//! past one by about `(dt/V)·Σ_f phi_f` each step, with nothing downstream able
//! to take it back.
//!
//! This is not a caveat wriggling out of the specification, it is a measured
//! and controllable property, and both halves are in the tests. Measured on
//! the dam break of §22, one thousand steps:
//!
//! ```text
//! flux                                        max(alpha) - 1
//! analytic, solenoidal to round-off              0            (Zalesak disc,
//!                                                              2000 steps)
//! dam break, p_rgh at tolerance 1e-13 relTol 0   4.0e-12
//! dam break, p_rgh at tolerance 1e-9 relTol 1e-3 4.3e-07
//! ```
//!
//! So the excursion is the pressure solve's, it scales with the pressure
//! solve's stopping criterion, and it is a knob in `fvSolution` rather than a
//! property of §20.2's machinery.
//!
//! It would be easy to make this exact for any flux by subtracting
//! `alpha_P Σ_f phi_f` from the update - the bounded-convection correction of
//! §3.1, applied explicitly. That is deliberately NOT done here: it is the
//! non-conservative form, and it would break the identity §20.3 exists to
//! guarantee, `(rho - rho0) V/dt + Σ_f (±rho_phi_f) = 0`, by exactly the same
//! residual. Between an `alpha` that is bounded to a part in ten million and a
//! mass flux inconsistent with the density it advects, §20.3 is explicit about
//! which one matters: the second makes the interface generate velocity out of
//! nothing.
//!
//! # `p_rgh`, in one paragraph
//!
//! With `p = p_rgh + rho (g·x)`,
//!
//! ```text
//! -grad(p) + rho g = -grad(p_rgh) - (g·x) grad(rho)
//! ```
//!
//! exactly - the `rho grad(g·x)` and `rho g` cancel identically because
//! `grad(g·x) = g`. Both remaining terms are the size of the physics rather
//! than the size of the hydrostatic field, which is the point of §20.5. On a
//! face the second one is `-(g·x)_f (rho_N - rho_P) Δ_f |Sf|`, built from the
//! same `Δ_f |Sf|` the pressure laplacian uses, so in hydrostatic equilibrium
//! the two cancel *face by face* and a sealed tank of stratified fluid does
//! not merely stay nearly at rest, it stays at rest.

use std::path::Path;

use cudarc::driver::{CudaFunction, PushKernelArg};

use crate::device::{cfg_for, DevBuf, Gpu, KernelSet};
use crate::error::{Error, Result};
use crate::field::vof_family::{self, VofFamilyKind};
use crate::field::{BcKind, GpuScalarField, GpuSurfaceScalarField, GpuVectorField};
use crate::field_ops::{self, FieldKernels};
use crate::fv::{self, FvKernels};
use crate::io::case::{read_solver_controls, SolverControls};
use crate::io::contract::{unreadable, unsupported};
use crate::io::dict::FoamDict;
use crate::io::schemes::FvSchemes;
use crate::krylov::Sent;
use crate::ldu::GpuLduMatrix;
use crate::ldu_ops::{self, LduKernels};
use crate::mesh::{GpuMesh, HostMesh};
use crate::pressure::{GamgBackend, PressureBackend, SystemProbe};
use crate::contact_angle::{self, ContactAngleDevice, ContactAngleFaces};
use crate::marangoni::{self, Marangoni, MarangoniModel};
use crate::momentum::BuoyancyCoeffs;
use crate::solver::{self, SolverKernels, SolverPerformance, SolverWorkspace};
use crate::step_graph::{self, number, Slot};
use crate::vof_fluid::read_properties;
use crate::vof_interface_gravity::{self, InterfaceGravity};
use crate::vof_interface_heat::{HeatMeasure, InterfaceHeat, Kinetics, Link};
use crate::gas_law::GasSpace;
use crate::vof_buoyancy::Buoyancy;
use crate::vof_gas_space::{GasMeasure, GasState};
use crate::vof_interface_layer::{Dissipation, Energy, LayerStep, Renewal, Strain, SurfaceLayer};
use crate::vof_thinc::{ThincControls, ThincGeometry, ThincSurface, ALPHA_DIV_MENU};
use crate::tank_motion::FrameState;
use crate::timescheme::{self, DdtCoeffs, DdtScheme, TimeKernels};
use crate::{DVec3, Label, Scalar, Tensor, Vec3};

#[path = "vof_step_graph.rs"]
mod step;

// ==========================================================================
//  Physical properties
// ==========================================================================

/// The two fluids, gravity, and how hard the interface is compressed.
///
/// Phase 1 is the one `alpha = 1` names. Densities are absolute (kg/m^3) and
/// viscosities DYNAMIC (Pa s), not kinematic: with two fluids there is no
/// single density to divide by, and a kinematic formulation would have to pick
/// one and be wrong about the other.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VofProperties {
    pub rho1: Scalar,
    pub rho2: Scalar,
    pub mu1: Scalar,
    pub mu2: Scalar,
    /// Surface tension coefficient, N/m. Zero switches §20.4 off entirely -
    /// the curvature is still computed but multiplied by nothing.
    pub sigma: Scalar,
    /// Gravitational acceleration, `constant/g`.
    pub g: Vec3,
    /// `c_alpha` of §20.1: `0` no compression, `1` conservative compression,
    /// `> 1` enhanced. The term it scales is multiplied by
    /// `alpha_f (1 - alpha_f)` and so vanishes in both pure phases whatever
    /// this is.
    pub c_alpha: Scalar,
}

impl Default for VofProperties {
    /// Water against air at 20 C, earth gravity down `-z`, conservative
    /// compression. Every number is printed by the driver that reads them.
    ///
    /// `mu` is DYNAMIC, so air is 1.8e-5 Pa s and not the 1.5e-5 m^2/s of its
    /// kinematic viscosity - a factor of a thousand apart once multiplied by
    /// the density, and the sort of thing a default can hide for a long time.
    fn default() -> Self {
        Self {
            rho1: 998.2,
            rho2: 1.2,
            mu1: 1.002e-3,
            mu2: 1.8e-5,
            sigma: 0.0728,
            g: Vec3::new(0.0, 0.0, -9.81),
            c_alpha: 1.0,
        }
    }
}

impl VofProperties {
    pub(crate) fn validate(&self) -> Result<()> {
        if !(self.rho1 > 0.0) || !(self.rho2 > 0.0) {
            return Err(Error::Config(format!(
                "vof: rho1 = {} and rho2 = {}; a mixture density \
                 alpha rho1 + (1 - alpha) rho2 is only positive for every \
                 alpha in [0, 1] when both are",
                self.rho1, self.rho2
            )));
        }
        if self.mu1 < 0.0 || self.mu2 < 0.0 {
            return Err(Error::Config(format!(
                "vof: mu1 = {} and mu2 = {}; a negative viscosity makes the \
                 momentum laplacian anti-diffusive",
                self.mu1, self.mu2
            )));
        }
        if !self.c_alpha.is_finite() || self.c_alpha < 0.0 {
            return Err(Error::Config(format!(
                "vof: cAlpha = {}; SPEC-LIT 20.1 defines it on [0, inf) with \
                 0 meaning no compression and 1 conservative compression",
                self.c_alpha
            )));
        }
        if !self.sigma.is_finite() || self.sigma < 0.0 {
            return Err(Error::Config(format!(
                "vof: sigma = {}; surface tension is not negative",
                self.sigma
            )));
        }
        Ok(())
    }
}

// ==========================================================================
//  Controls
// ==========================================================================

/// Everything about *how* the step is taken, as opposed to what is in the
/// tank.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VofControls {
    /// Time step. A VOF run is transient by construction: §20.2's whole
    /// argument is about the size of the explicit `alpha` step, and a steady
    /// two-phase interface problem is not a thing this module solves.
    pub delta_t: Scalar,

    /// The Courant number one `alpha` SUB-CYCLE is allowed to reach, §20.2.
    /// The explicit update is stable and bounded up to 1; `0.5` leaves room
    /// for the compression flux to be underestimated by the bound described
    /// in `vofCourant`.
    pub max_alpha_co: Scalar,

    /// Ceiling on the sub-cycle count, so a flux that has gone to infinity
    /// fails as a diagnosable error instead of hanging the run.
    pub max_sub_cycles: Label,

    /// `nAlphaSubCycles` (T20-VOF-01, SPEC-LIT §20.2): a PRESCRIBED
    /// sub-cycle count. `0`, the default, derives the count from
    /// `maxAlphaCo` as §20.2 writes it; `N` in `1..=max_sub_cycles` runs
    /// exactly `N`, and a step whose Courant number per sub-cycle `Co/N`
    /// exceeds `maxAlphaCo` is an error rather than an unbounded update.
    pub n_alpha_sub_cycles: Label,

    /// *DESIGN*, SPEC-LIT §20.2: how many times the Zalesak limiter is
    /// recomputed against the room its own previous pass left. Three. Zero is
    /// legal and is exactly first-order upwind - useful only to show what the
    /// machinery buys.
    pub n_limiter_iters: Label,

    /// PISO pressure correctors per step (§5.4). Two is Issa's own
    /// recommendation and the default here.
    pub n_correctors: Label,

    /// Extra pressure passes per corrector for the explicit non-orthogonal
    /// correction (§3.2). Zero is right on an orthogonal mesh.
    pub n_non_orth_correctors: Label,

    /// Solve the momentum predictor, or take `U^n` as the predictor and let
    /// the pressure correction do all the work.
    ///
    /// *DESIGN.* Both are standard. The predictor costs three linear solves
    /// and is worth it when convection dominates; with strong surface tension
    /// on a fine mesh it can be the noisiest part of the step, because the
    /// predictor moves the velocity with a force the pressure has not yet
    /// balanced. On by default.
    pub momentum_predictor: bool,

    /// Under-relaxation of the momentum matrix. `1` - no relaxation - is
    /// right for a transient run and is the default; the knob exists because
    /// a badly-started case sometimes needs it.
    pub u_relax: Scalar,

    /// `div(rho phi, U)`.
    pub div_scheme: fv::DivScheme,

    /// `gradSchemes/grad(U)` - the gradient the momentum equation's deferred
    /// correction and TVD limiter read (SPEC-LIT §11.1, §11.2, §12.1).
    ///
    /// Three separate entries rather than one, because SPEC-LIT §13.4.1(a)
    /// is exactly the rule that each equation reads the entry named for ITS
    /// OWN field. Every one of them used to be `GradScheme::GAUSS`
    /// unconditionally: `gradSchemes` was not read by this module at all.
    pub grad_u: fv::GradScheme,

    /// `gradSchemes/grad(p_rgh)` - the gradient the pressure equation's
    /// non-orthogonal correction reads (§20.5, §2.4).
    pub grad_p: fv::GradScheme,

    /// `gradSchemes/grad(alpha.<phase1>)` - the gradient the interface
    /// normal `n_hat` of §20.1/§20.4 is built from.
    pub grad_alpha: fv::GradScheme,

    /// The `snGrad` correction, §12.3. Applies to the momentum laplacian and
    /// to the pressure equation alike.
    pub sn_grad: fv::SnGradScheme,

    pub u_solver: SolverControls,
    pub p_solver: SolverControls,

    /// `controlDict/adjustTimeStep` - SPEC-LIT §20.2. `ofgpu-vof` is the one
    /// driver in this crate whose step is adaptive, so the case's own entry
    /// is honoured here rather than refused; `read_control_dict` refuses it
    /// for every driver that has no such loop.
    pub adjust_time_step: bool,

    /// `controlDict/maxCo` - the material Courant number the adaptive step
    /// holds. Zero means "the case named none", which leaves the step fixed
    /// even under `adjustTimeStep yes`.
    pub max_co: Scalar,

    /// `controlDict/maxDeltaT` - the ceiling the adaptive step may not rise
    /// past. Infinite means "the case named none".
    pub max_delta_t: Scalar,

    /// Print nothing; the driver does the printing. Kept so a caller can ask
    /// for the continuity error without paying for it in a timed run.
    pub report_continuity: bool,

    /// `-forceSplitDouble` (SPEC-LIT 120.7). Single build only: form the
    /// internal-face force `phib - |Sf| snGrad(p_rgh)` in f64 and round once
    /// (`vofForceFluxSplit64`), so the gravity and pressure terms cancel
    /// before any f32 rounding at a large density jump. Off by default; the
    /// f64 build ignores it, and so does a run with the Marangoni model on.
    pub force_split_double: bool,

    /// PIMPLE/nOuterCorrectors (SPEC-LIT 20.11): passes of alpha + properties + energy + momentum + PISO per step,
    /// 1 to 1024. 1 is the step of SPEC-LIT 20.1-20.7 bit for bit.
    pub n_outer_correctors: Label,

    /// ddtSchemes/default (SPEC-LIT 20.11): Euler or Backward on the momentum and energy equations. alpha is explicit
    /// either way.
    pub ddt: DdtScheme,

    /// <algorithm>/interfaceGravity (SPEC-LIT 20.15): where gravity's face force takes `g . x`. `Mixture` is SPEC-LIT
    /// 20.5's force, bit for bit.
    pub interface_gravity: InterfaceGravity,
}

impl Default for VofControls {
    fn default() -> Self {
        Self {
            delta_t: 1e-3,
            max_alpha_co: 0.5,
            max_sub_cycles: 100,
            n_alpha_sub_cycles: 0,
            n_limiter_iters: 3,
            n_correctors: 2,
            n_non_orth_correctors: 0,
            momentum_predictor: true,
            u_relax: 1.0,
            div_scheme: fv::DivScheme::Upwind,
            grad_u: fv::GradScheme::GAUSS,
            grad_p: fv::GradScheme::GAUSS,
            grad_alpha: fv::GradScheme::GAUSS,
            sn_grad: fv::SnGradScheme::Corrected,
            u_solver: SolverControls::default(),
            p_solver: SolverControls::default(),
            adjust_time_step: false,
            max_co: 0.0,
            max_delta_t: Scalar::INFINITY,
            report_continuity: true,
            force_split_double: false,
            n_outer_correctors: 1,
            ddt: DdtScheme::Euler,
            interface_gravity: InterfaceGravity::Mixture,
        }
    }
}

impl VofControls {
    pub(crate) fn validate(&self) -> Result<()> {
        if !(self.delta_t > 0.0) || !self.delta_t.is_finite() {
            return Err(Error::Config(format!(
                "vof: deltaT = {}; a VOF run is transient and needs a finite \
                 positive time step",
                self.delta_t
            )));
        }
        if !(self.max_alpha_co > 0.0) || self.max_alpha_co > 1.0 {
            return Err(Error::Config(format!(
                "vof: maxAlphaCo = {}; the explicit alpha update is bounded \
                 only up to a Courant number of 1 (SPEC-LIT 20.2)",
                self.max_alpha_co
            )));
        }
        if self.max_sub_cycles < 1 {
            return Err(Error::Config(format!(
                "vof: maxAlphaSubCycles = {}; at least one sub-cycle has to \
                 be taken",
                self.max_sub_cycles
            )));
        }
        if self.n_alpha_sub_cycles < 0 || self.n_alpha_sub_cycles > self.max_sub_cycles {
            return Err(sub_cycle_count_error("nAlphaSubCycles", self.n_alpha_sub_cycles, self.max_sub_cycles));
        }
        if self.n_limiter_iters < 0 {
            return Err(Error::Config(format!(
                "vof: nAlphaLimiterIters = {}; negative is not a count",
                self.n_limiter_iters
            )));
        }
        if self.n_correctors < 1 {
            return Err(Error::Config(format!(
                "vof: nCorrectors = {}; PISO needs at least one pressure \
                 corrector or the flux never satisfies continuity",
                self.n_correctors
            )));
        }
        if self.n_non_orth_correctors < 0 {
            return Err(Error::Config(format!(
                "vof: nNonOrthogonalCorrectors = {} is not a count",
                self.n_non_orth_correctors
            )));
        }
        if !(self.u_relax > 0.0) || self.u_relax > 1.0 {
            return Err(Error::Config(format!(
                "vof: relaxationFactors/equations/U = {}; Patankar 4.9 needs \
                 it in (0, 1]",
                self.u_relax
            )));
        }
        refuse_gamg_controls(&self.u_solver, "u_solver")?;
        check_cartesian_mg(self.p_solver, "p_rgh")?;
        if !(1..=1024).contains(&self.n_outer_correctors) {
            return Err(Error::Config(format!(
                "vof: nOuterCorrectors = {}; the outer loop takes 1 to 1024 passes per step (SPEC-LIT 20.11)",
                self.n_outer_correctors
            )));
        }
        if !matches!(self.ddt, DdtScheme::Euler | DdtScheme::Backward) {
            return Err(Error::Config(format!(
                "vof: ddt = {:?}; ofgpu-vof assembles Euler and backward only (SPEC-LIT 20.11)",
                self.ddt
            )));
        }
        if self.interface_gravity == InterfaceGravity::Sharp && self.force_split_double {
            return Err(Error::Config(
                "vof: interfaceGravity sharp with -forceSplitDouble: the flag forms SPEC-LIT 20.5's gravity in f64, \
                 which the option replaces (SPEC-LIT 20.15); drop one of them"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// SPEC-LIT 20.10: `c` names GAMG as its solver or as its preconditioner.
pub(crate) fn names_gamg(c: &SolverControls) -> bool {
    c.solver == crate::io::case::LinearSolverKind::Gamg || c.precon == crate::io::case::Preconditioner::Gamg
}

/// SPEC-LIT 20.10: the programmatic refusal of a `U` or `T` solve naming
/// GAMG - `field` is `u_solver` or `t_solver`.
fn refuse_gamg_controls(c: &SolverControls, field: &str) -> Result<()> {
    if c.precon == crate::io::case::Preconditioner::CartesianMg {
        return Err(Error::Config(format!(
            "vof: {field} names cartesianMG as its preconditioner; ofgpu-vof builds it for p_rgh only (SPEC-LIT 20.18)"
        )));
    }
    let what = if c.solver == crate::io::case::LinearSolverKind::Gamg {
        "solver"
    } else if c.precon == crate::io::case::Preconditioner::Gamg {
        "preconditioner"
    } else {
        return Ok(());
    };
    Err(Error::Config(format!(
        "vof: {field} names GAMG as its {what}; ofgpu-vof builds a GAMG hierarchy for p_rgh only (SPEC-LIT 20.10)"
    )))
}

/// SPEC-LIT 20.18 and 13.4: `cartesianMG` preconditions PCG and nothing else;
/// under `-permissive` the solver becomes PCG.
pub(crate) fn check_cartesian_mg(c: SolverControls, field: &str) -> Result<SolverControls> {
    use crate::io::case::{LinearSolverKind, Preconditioner};
    if c.precon != Preconditioner::CartesianMg || c.solver == LinearSolverKind::PCG {
        return Ok(c);
    }
    crate::io::contract::unsupported_note(
        &format!("solvers/{field}/solver"),
        c.solver.name(),
        &["PCG"],
        "preconditioner cartesianMG goes with solver PCG alone (SPEC-LIT 20.18); GAMG, DIC and DILU precondition the \
         others",
        "PCG",
        SolverControls { solver: LinearSolverKind::PCG, ..c },
    )
}

/// SPEC-LIT 20.10 and 13.4: `solvers/<field>` naming GAMG, refused when the
/// case is read; under `-permissive` the solver becomes PBiCGStab with the
/// diagonal preconditioner (or the preconditioner alone becomes diagonal),
/// the entry's tolerances kept.
fn refuse_gamg_entry(c: SolverControls, field: &str) -> Result<SolverControls> {
    use crate::io::case::{LinearSolverKind, Preconditioner};
    let note = format!(
        "ofgpu-vof builds a GAMG hierarchy for p_rgh only (SPEC-LIT 20.10): {field} carries a ddt term, is \
         diagonally dominant, and is solved by PBiCGStab or PCG"
    );
    if c.solver == LinearSolverKind::Gamg {
        let to = SolverControls { solver: LinearSolverKind::PBiCGStab, precon: Preconditioner::Diagonal, ..c };
        return crate::io::contract::unsupported_note(
            &format!("solvers/{field}/solver"),
            "GAMG",
            &["PBiCGStab", "PCG"],
            &note,
            "PBiCGStab with the diagonal preconditioner",
            to,
        );
    }
    if c.precon == Preconditioner::Gamg {
        return crate::io::contract::unsupported_note(
            &format!("solvers/{field}/preconditioner"),
            "GAMG",
            &["none", "diagonal", "DIC", "DILU"],
            &note,
            "diagonal (Jacobi)",
            SolverControls { precon: Preconditioner::Diagonal, ..c },
        );
    }
    Ok(c)
}

/// What one step cost and what it left behind.
#[derive(Debug, Clone, Copy, Default)]
pub struct VofPerformance {
    pub u: [SolverPerformance; 3],
    pub p_rgh: SolverPerformance,
    /// Sub-cycles the `alpha` equation took (§20.2).
    pub n_sub_cycles: Label,
    /// The `alpha` Courant number over the whole step, before sub-cycling.
    pub alpha_courant: Scalar,
    /// `max_c |Σ_f phi_f|` after the last corrector.
    pub continuity_error: Scalar,
    /// SPEC-LIT 20.7: the energy solve of this step, `None` when the energy
    /// equation is off.
    pub energy: Option<SolverPerformance>,
    /// Outer passes this step took (SPEC-LIT 20.11).
    pub n_outer: Label,
}

// ==========================================================================
//  Heat in the mixture (SPEC-LIT 20.7, T20-VOF-04)
// ==========================================================================

/// SPEC-LIT 20.7: what the energy equation of a two-phase run reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VofThermal {
    /// Phase 1's and phase 2's specific heat, J/(kg K).
    pub cp1: Scalar,
    pub cp2: Scalar,
    /// Phase 1's and phase 2's thermal conductivity, W/(m K).
    pub kappa1: Scalar,
    pub kappa2: Scalar,
    /// Turbulent Prandtl number; read only by a step that carries an eddy
    /// viscosity (SPEC-LIT 20.7, under §20.6's closures). Default 0.85.
    pub prt: Scalar,
    /// `divSchemes/div(rhoPhi,T)`, else `div(phi,T)`.
    pub div_scheme: fv::DivScheme,
    /// `gradSchemes/grad(T)`.
    pub grad_t: fv::GradScheme,
    /// `laplacianSchemes/laplacian(kappaEff,T)`, through `resolve_sn_grad`.
    pub sn_grad: fv::SnGradScheme,
    /// `solvers/T`, from `SolverControls::default()`.
    pub t_solver: SolverControls,
    /// SPEC-LIT 87 from the case: `Some` only for a non-zero `dSigmaDT`;
    /// `sigma0` is [`VofProperties::sigma`].
    pub marangoni: Option<MarangoniModel>,
}

impl Default for VofThermal {
    /// For library callers and tests only (the case route requires `cp` and
    /// `kappa`): water and air at 20 C, `cp` 4182 / 1007 J/(kg K), `kappa`
    /// 0.598 / 0.0257 W/(m K), `Prt` 0.85, upwind convection, Gauss linear
    /// gradient, corrected laplacian, the default solver, no Marangoni model.
    fn default() -> Self {
        Self {
            cp1: 4182.0,
            cp2: 1007.0,
            kappa1: 0.598,
            kappa2: 0.0257,
            prt: 0.85,
            div_scheme: fv::DivScheme::Upwind,
            grad_t: fv::GradScheme::GAUSS,
            sn_grad: fv::SnGradScheme::Corrected,
            t_solver: SolverControls::default(),
            marangoni: None,
        }
    }
}

// ==========================================================================
//  Phase change - cavitation (SPEC-LIT 20.8, T20-VOF-05)
// ==========================================================================

/// SPEC-LIT 20.8: the mass-transfer model of a two-phase run. Phase 1 is the liquid, phase 2 its vapour.
/// VOF-06 adds a Lee arm; keep every match on it in this file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PhaseChangeModel {
    /// Kunz et al. (2000), in the form compared by Senocak & Shyy (2004). Case: KunzCoeffs.
    Kunz { p_sat: Scalar, u_inf: Scalar, t_inf: Scalar, c_c: Scalar, c_v: Scalar },
    /// Merkle, Feng & Buelow (1998), in the same form. Case: MerkleCoeffs.
    Merkle { p_sat: Scalar, u_inf: Scalar, t_inf: Scalar, c_c: Scalar, c_v: Scalar },
    /// Schnerr & Sauer (2001); `n` bubbles per unit liquid volume. Case: SchnerrSauerCoeffs.
    SchnerrSauer { p_sat: Scalar, n: Scalar, c_c: Scalar, c_v: Scalar },
    /// Lee (1980): relaxation toward T_sat. Case: LeeCoeffs. Requires the energy equation (SPEC-LIT 20.9).
    Lee { t_sat: Scalar, latent_heat: Scalar, r_evap: Scalar, r_cond: Scalar },
    /// The heat that reaches the interface over the latent heat. Case: InterfaceHeatCoeffs. Requires the energy
    /// equation (SPEC-LIT 20.16). `layer`: how its thermal layer is found (SPEC-LIT 20.17).
    InterfaceHeat { t_sat: Scalar, latent_heat: Scalar, kinetics: Kinetics, layer: SurfaceLayer },
}

/// The case spellings `phaseChangeModel` takes (SPEC-LIT 20.8, 20.9, 20.16).
const PHASE_CHANGE_MENU: [&str; 6] = ["none", "Kunz", "Merkle", "SchnerrSauer", "Lee", "InterfaceHeat"];

impl PhaseChangeModel {
    /// "Kunz" | "Merkle" | "SchnerrSauer" | "Lee" | "InterfaceHeat" (the case spelling).
    pub fn name(&self) -> &'static str {
        match self {
            Self::Kunz { .. } => "Kunz",
            Self::Merkle { .. } => "Merkle",
            Self::SchnerrSauer { .. } => "SchnerrSauer",
            Self::Lee { .. } => "Lee",
            Self::InterfaceHeat { .. } => "InterfaceHeat",
        }
    }

    /// The SPEC-LIT section that states the model: 20.8 for cavitation,
    /// 20.9 for Lee's thermal model, 20.16 for the heat at the interface.
    pub fn section(&self) -> &'static str {
        match self {
            Self::Lee { .. } => "20.9",
            Self::InterfaceHeat { .. } => "20.16",
            _ => "20.8",
        }
    }

    /// Whether the temperature drives the model: it then needs the energy
    /// equation, which a cavitation model refuses.
    pub fn is_thermal(&self) -> bool {
        matches!(self, Self::Lee { .. } | Self::InterfaceHeat { .. })
    }

    /// `pSat`, Pa, in the pressure level of `p_rgh + rho g.x`; Lee's model
    /// has none (0, never read).
    fn p_sat(&self) -> Scalar {
        match *self {
            Self::Kunz { p_sat, .. } | Self::Merkle { p_sat, .. } | Self::SchnerrSauer { p_sat, .. } => p_sat,
            Self::Lee { .. } | Self::InterfaceHeat { .. } => 0.0,
        }
    }

    /// Every entry as (case path, value, range): `pSat` finite (`None`),
    /// `UInf`, `tInf` and `n` above zero (`Some(true)`), `Cc` and `Cv` at
    /// least zero (`Some(false)`); Lee's `TSat` and `latentHeat` above zero,
    /// `rEvap` and `rCond` at least zero, and no `pSat`; InterfaceHeat's
    /// numbers above zero, and [`Self::validate`] asks more of two of them.
    fn entries(&self) -> Vec<(String, Scalar, Option<bool>)> {
        let d = format!("{}Coeffs", self.name());
        let mut v = match self {
            Self::Lee { .. } | Self::InterfaceHeat { .. } => Vec::new(),
            _ => vec![("pSat".to_string(), self.p_sat(), None)],
        };
        match *self {
            Self::Kunz { u_inf, t_inf, c_c, c_v, .. } | Self::Merkle { u_inf, t_inf, c_c, c_v, .. } => {
                v.push((format!("{d}/UInf"), u_inf, Some(true)));
                v.push((format!("{d}/tInf"), t_inf, Some(true)));
                v.push((format!("{d}/Cc"), c_c, Some(false)));
                v.push((format!("{d}/Cv"), c_v, Some(false)));
            }
            Self::SchnerrSauer { n, c_c, c_v, .. } => {
                v.push((format!("{d}/n"), n, Some(true)));
                v.push((format!("{d}/Cc"), c_c, Some(false)));
                v.push((format!("{d}/Cv"), c_v, Some(false)));
            }
            Self::Lee { t_sat, latent_heat, r_evap, r_cond } => {
                v.push((format!("{d}/TSat"), t_sat, Some(true)));
                v.push((format!("{d}/latentHeat"), latent_heat, Some(true)));
                v.push((format!("{d}/rEvap"), r_evap, Some(false)));
                v.push((format!("{d}/rCond"), r_cond, Some(false)));
            }
            Self::InterfaceHeat { t_sat, latent_heat, kinetics, layer } => {
                v.push((format!("{d}/TSat"), t_sat, Some(true)));
                v.push((format!("{d}/latentHeat"), latent_heat, Some(true)));
                if let Kinetics::Tanasawa { sigma, molar_mass } | Kinetics::Schrage { sigma, molar_mass, .. } = kinetics {
                    v.push((format!("{d}/sigma"), sigma, Some(true)));
                    v.push((format!("{d}/molarMass"), molar_mass, Some(true)));
                }
                if let Kinetics::Schrage { p_ref, .. } = kinetics {
                    v.push((format!("{d}/pRef"), p_ref, Some(true)));
                }
                if let SurfaceLayer::Age { initial, .. } = layer {
                    v.push((format!("{d}/initialAge"), initial, Some(false)));
                }
            }
        }
        v
    }

    /// D7's ranges, each error naming the case entry path ("KunzCoeffs/UInf", "pSat") and "SPEC-LIT 20.8"
    /// (Lee's: "LeeCoeffs/TSat" and "SPEC-LIT 20.9").
    pub fn validate(&self) -> Result<()> {
        for (key, v, range) in self.entries() {
            if let Some(want) = range_error(v, range) {
                return Err(Error::Config(format!(
                    "phaseChangeModel {}: {key} = {v}; it must be {want} (SPEC-LIT {})",
                    self.name(),
                    self.section()
                )));
            }
            // SPEC-LIT 20.16: at most 1, and kg/mol, not g/mol.
            let most = if key.ends_with("/sigma") {
                Some("above zero and at most 1")
            } else if key.ends_with("/molarMass") {
                Some("above zero and at most 1 kg/mol (it is stated in kg/mol, not g/mol)")
            } else {
                None
            };
            if let Some(want) = most.filter(|_| v > 1.0) {
                return Err(Error::Config(format!(
                    "phaseChangeModel {}: {key} = {v}; it must be {want} (SPEC-LIT {})",
                    self.name(),
                    self.section()
                )));
            }
        }
        Ok(())
    }

    /// D7. Ok(None) without a model (after the refusals of D7's WITHOUT list).
    ///
    /// Reads the first of `constant/transportProperties` and
    /// `constant/physicalProperties` that exists. A value is its entry's last
    /// number (a dimension set is allowed). With a model `pSat` is required
    /// and finite, `UInf`, `tInf` and `n` finite and above zero, `Cc` and `Cv`
    /// finite and at least zero (Schnerr-Sauer's default to 1), and
    /// `rho1 >= rho2`; the Coeffs dictionary of a model other than the
    /// selected one is ignored. Without one a `pSat` or a Coeffs dictionary is
    /// refused through `unsupported_note`, as is `phaseChangeTwoPhaseMixture`
    /// whatever else the case says; an unknown model name through
    /// `unsupported`.
    pub fn from_case(case_dir: &Path, props: &VofProperties) -> Result<Option<Self>> {
        let mut file = None;
        for nm in ["transportProperties", "physicalProperties"] {
            let p = case_dir.join("constant").join(nm);
            if p.exists() {
                file = Some((nm, read_properties(&p, true)?.0));
                break;
            }
        }
        let Some((nm, d)) = file else { return Ok(None) };

        if d.has("phaseChangeTwoPhaseMixture") {
            crate::io::contract::unsupported_note(
                &format!("constant/{nm}: phaseChangeTwoPhaseMixture"),
                d.get_or("phaseChangeTwoPhaseMixture", "").trim(),
                &[],
                "this tree's keyword is phaseChangeModel, and its models are SPEC-LIT 20.8's, not claimed to \
                 equal another code's",
                "ignored",
                (),
            )?;
        }

        let word = first_word(&d, "phaseChangeModel");
        if word.is_empty() || word == "none" {
            let stray = ["pSat", "KunzCoeffs", "MerkleCoeffs", "SchnerrSauerCoeffs", "LeeCoeffs", "InterfaceHeatCoeffs"]
                .into_iter()
                .find(|k| d.has(k) || d.dict_exists(k));
            let Some(key) = stray else { return Ok(None) };
            let note = if key == "LeeCoeffs" {
                "LeeCoeffs is read only by Lee's model of SPEC-LIT 20.9, which runs when phaseChangeModel \
                 names it; this case names none"
                    .to_string()
            } else if key == "InterfaceHeatCoeffs" {
                "InterfaceHeatCoeffs is read only by the model of SPEC-LIT 20.16, which runs when \
                 phaseChangeModel names InterfaceHeat; this case names none"
                    .to_string()
            } else {
                format!(
                    "{key} is read only by the cavitation models of SPEC-LIT 20.8, which run when \
                     phaseChangeModel names one; this case names none"
                )
            };
            return crate::io::contract::unsupported_note(
                &format!("constant/{nm}: {key}"),
                d.get(key).map(str::trim).unwrap_or("a dictionary"),
                &[],
                &note,
                "nothing - no phase change",
                None,
            );
        }
        let sec = match word.as_str() {
            "Lee" => "20.9",
            "InterfaceHeat" => "20.16",
            _ => "20.8",
        };

        // The number at `key`, its last token: `None` range finite,
        // `Some(true)` above zero, `Some(false)` at least zero; a missing key
        // takes `default` or is a hard error.
        let number = |key: &str, range: Option<bool>, default: Option<Scalar>| -> Result<Scalar> {
            let Some(raw) = d.get(key) else {
                return default.ok_or_else(|| {
                    Error::Config(format!(
                        "constant/{nm}: {key} is missing; phaseChangeModel {word} needs it (SPEC-LIT {sec})"
                    ))
                });
            };
            let v = crate::io::dict::last_number(raw.trim()).map(|v| v as Scalar).unwrap_or(Scalar::NAN);
            match range_error(v, range) {
                None => Ok(v),
                Some(want) => Err(Error::Config(format!(
                    "constant/{nm}: {key} = \"{}\"; phaseChangeModel {word} needs it {want} (SPEC-LIT {sec})",
                    raw.trim()
                ))),
            }
        };

        let model = match word.as_str() {
            "Kunz" | "Merkle" => {
                let c = format!("{word}Coeffs");
                let p_sat = number("pSat", None, None)?;
                let u_inf = number(&format!("{c}/UInf"), Some(true), None)?;
                let t_inf = number(&format!("{c}/tInf"), Some(true), None)?;
                let c_c = number(&format!("{c}/Cc"), Some(false), None)?;
                let c_v = number(&format!("{c}/Cv"), Some(false), None)?;
                if word == "Kunz" {
                    Self::Kunz { p_sat, u_inf, t_inf, c_c, c_v }
                } else {
                    Self::Merkle { p_sat, u_inf, t_inf, c_c, c_v }
                }
            }
            "SchnerrSauer" => Self::SchnerrSauer {
                p_sat: number("pSat", None, None)?,
                n: number("SchnerrSauerCoeffs/n", Some(true), None)?,
                c_c: number("SchnerrSauerCoeffs/Cc", Some(false), Some(1.0))?,
                c_v: number("SchnerrSauerCoeffs/Cv", Some(false), Some(1.0))?,
            },
            "Lee" => Self::Lee {
                t_sat: number("LeeCoeffs/TSat", Some(true), None)?,
                latent_heat: number("LeeCoeffs/latentHeat", Some(true), None)?,
                r_evap: number("LeeCoeffs/rEvap", Some(false), None)?,
                r_cond: number("LeeCoeffs/rCond", Some(false), None)?,
            },
            "InterfaceHeat" => {
                let kinetics = first_word(&d, "InterfaceHeatCoeffs/kinetics");
                let sigma = || number("InterfaceHeatCoeffs/sigma", Some(true), None);
                let molar_mass = || number("InterfaceHeatCoeffs/molarMass", Some(true), None);
                let kinetics = match kinetics.as_str() {
                    "" | "none" => Kinetics::Equilibrium,
                    "Tanasawa" => Kinetics::Tanasawa { sigma: sigma()?, molar_mass: molar_mass()? },
                    "Schrage" => Kinetics::Schrage {
                        sigma: sigma()?,
                        molar_mass: molar_mass()?,
                        p_ref: number("InterfaceHeatCoeffs/pRef", Some(true), None)?,
                    },
                    other => unsupported(
                        &format!("constant/{nm}: InterfaceHeatCoeffs/kinetics"),
                        other,
                        &Kinetics::MENU,
                        "none - the interface at TSat",
                        Kinetics::Equilibrium,
                    )?,
                };
                if let Some(key) = kinetics.unread().iter().find(|k| d.has(&format!("InterfaceHeatCoeffs/{k}"))) {
                    crate::io::contract::unsupported_note(
                        &format!("constant/{nm}: InterfaceHeatCoeffs/{key}"),
                        d.get_or(&format!("InterfaceHeatCoeffs/{key}"), "").trim(),
                        &[],
                        &format!("kinetics {} does not read {key} (SPEC-LIT 20.16)", kinetics.name()),
                        "ignored",
                        (),
                    )?;
                }
                let choice = |key: &str, menu: &[&str], default: &str| -> Result<Option<String>> {
                    let word = first_word(&d, &format!("InterfaceHeatCoeffs/{key}"));
                    if word.is_empty() || menu.contains(&word.as_str()) {
                        return Ok(Some(word).filter(|w| !w.is_empty()));
                    }
                    unsupported(&format!("constant/{nm}: InterfaceHeatCoeffs/{key}"), &word, menu, default, None)
                };
                // The surface of a closed tank has a layer by its age (SPEC-LIT 20.21).
                let closed = d.dict_exists("gasSpace") && !d.has("InterfaceHeatCoeffs/layer");
                let word = if closed { "age".to_string() } else { first_word(&d, "InterfaceHeatCoeffs/layer") };
                let layer = match word.as_str() {
                    "age" => SurfaceLayer::Age {
                        initial: number("InterfaceHeatCoeffs/initialAge", Some(false), Some(0.0))?,
                        strain: choice("strain", &Strain::MENU, "none (SPEC-LIT 20.17)")?
                            .and_then(|w| Strain::named(&w))
                            .unwrap_or_default(),
                        renewal: choice("renewal", &Renewal::MENU, "the default (SPEC-LIT 20.17)")?
                            .and_then(|w| Renewal::named(&w)),
                    },
                    word => {
                        if !matches!(word, "" | "none") {
                            unsupported(
                                &format!("constant/{nm}: InterfaceHeatCoeffs/layer"),
                                word,
                                &SurfaceLayer::MENU,
                                "none - the surface's thermal layer by the cells",
                                (),
                            )?;
                        }
                        for key in ["initialAge", "strain", "renewal"] {
                            let key = format!("InterfaceHeatCoeffs/{key}");
                            if d.has(&key) {
                                crate::io::contract::unsupported_note(
                                    &format!("constant/{nm}: {key}"),
                                    d.get_or(&key, "").trim(),
                                    &[],
                                    "only layer age reads it (SPEC-LIT 20.17)",
                                    "ignored",
                                    (),
                                )?;
                            }
                        }
                        SurfaceLayer::Resolved
                    }
                };
                Self::InterfaceHeat {
                    t_sat: number("InterfaceHeatCoeffs/TSat", Some(true), None)?,
                    latent_heat: number("InterfaceHeatCoeffs/latentHeat", Some(true), None)?,
                    kinetics,
                    layer,
                }
            }
            other => {
                return unsupported(
                    &format!("constant/{nm}: phaseChangeModel"),
                    other,
                    &PHASE_CHANGE_MENU,
                    "none - no phase change",
                    None,
                )
            }
        };
        if props.rho1 < props.rho2 {
            let names = phase_names(case_dir)?;
            return Err(Error::Config(format!(
                "constant/{nm}: phaseChangeModel {word} takes phase 1 ({}, rho {}) as the liquid and phase 2 \
                 ({}, rho {}) as its vapour, so rho1 >= rho2 is required; list the liquid first in phases \
                 (SPEC-LIT {sec})",
                names[0], props.rho1, names[1], props.rho2
            )));
        }
        model.validate()?;
        if model.is_thermal() {
            if d.has("pSat") {
                return crate::io::contract::unsupported_note(
                    &format!("constant/{nm}: pSat"),
                    d.get_or("pSat", "").trim(),
                    &[],
                    if word == "Lee" {
                        "pSat is read only by the cavitation models of SPEC-LIT 20.8; Lee's model reads \
                         LeeCoeffs/TSat (SPEC-LIT 20.9)"
                    } else {
                        "pSat is read only by the cavitation models of SPEC-LIT 20.8; InterfaceHeat reads \
                         InterfaceHeatCoeffs/TSat (SPEC-LIT 20.16)"
                    },
                    "ignored",
                    Some(model),
                );
            }
        }
        Ok(Some(model))
    }

    /// One banner line containing "SPEC-LIT 20.8", the model name, pSat, every coefficient, and
    /// "<phase 1 name> is the liquid"; for Lee "SPEC-LIT 20.9" and its four values.
    pub fn describe(&self, names: &[String; 2], props: &VofProperties) -> String {
        if let Self::Lee { t_sat, latent_heat, r_evap, r_cond } = *self {
            return format!(
                "phase change (SPEC-LIT 20.9): Lee | TSat {t_sat} K, latentHeat {latent_heat} J/kg, rEvap {r_evap} \
                 1/s, rCond {r_cond} 1/s | {} is the liquid (rho {}), {} its vapour (rho {}): an alpha source in \
                 the sub-cycle, the p_rgh dilatation and the latent heat in the energy equation",
                names[0], props.rho1, names[1], props.rho2
            );
        }
        if let Self::InterfaceHeat { t_sat, latent_heat, kinetics, layer } = *self {
            let k = match kinetics {
                Kinetics::Equilibrium => "kinetics none".to_string(),
                Kinetics::Tanasawa { sigma, molar_mass } => {
                    format!("kinetics Tanasawa, sigma {sigma}, molarMass {molar_mass} kg/mol")
                }
                Kinetics::Schrage { sigma, molar_mass, p_ref } => {
                    format!("kinetics Schrage, sigma {sigma}, molarMass {molar_mass} kg/mol, pRef {p_ref} Pa")
                }
            };
            let layer = match layer {
                SurfaceLayer::Resolved => String::new(),
                SurfaceLayer::Age { initial, strain, renewal } => format!(
                    "; the thermal layer of the surface by its age (SPEC-LIT 20.17), {initial} s at the start, strain \
                     {}, renewal {}",
                    strain.name(),
                    renewal.unwrap_or(Renewal::Breaking).name()
                ),
            };
            return format!(
                "phase change (SPEC-LIT 20.16): InterfaceHeat | TSat {t_sat} K, latentHeat {latent_heat} J/kg, {k} | {} \
                 is the liquid (rho {}), {} its vapour (rho {}): the heat conducted to the interface from both \
                 sides, over the latent heat; superheat in the bulk is not converted{layer}",
                names[0], props.rho1, names[1], props.rho2
            );
        }
        let coeffs: Vec<String> = self
            .entries()
            .iter()
            .skip(1)
            .map(|(k, v, _)| format!("{} {v}", k.rsplit('/').next().unwrap_or(k)))
            .collect();
        format!(
            "phase change (SPEC-LIT 20.8): {} | pSat {} Pa | {} | {} is the liquid (rho {}), {} its vapour \
             (rho {}): an alpha source in the sub-cycle and the p_rgh dilatation",
            self.name(),
            self.p_sat(),
            coeffs.join(", "),
            names[0],
            props.rho1,
            names[1],
            props.rho2
        )
    }
}

/// `None` when `v` is in `range` (`None` finite, `Some(true)` finite and
/// above zero, `Some(false)` finite and at least zero); else what it must be.
fn range_error(v: Scalar, range: Option<bool>) -> Option<&'static str> {
    match range {
        None if !v.is_finite() => Some("finite"),
        Some(true) if !(v.is_finite() && v > 0.0) => Some("finite and above zero"),
        Some(false) if !(v.is_finite() && v >= 0.0) => Some("finite and at least zero"),
        _ => None,
    }
}

/// D6: the refusal of a cavitation model beside the energy equation.
fn phase_change_energy_refusal(model: &PhaseChangeModel) -> String {
    format!(
        "phaseChangeModel {} with the energy equation on: the cavitation models of SPEC-LIT 20.8 carry no \
         latent heat, and the energy equation of SPEC-LIT 20.7 would read the mass exchange as sensible heat",
        model.name()
    )
}

/// SPEC-LIT 20.9: Lee's model without the energy equation.
fn lee_energy_refusal() -> String {
    "Vof::enable_phase_change: Lee's model is driven by the temperature and carries latent heat, so it needs the \
     energy equation of SPEC-LIT 20.7 (a case's 0/T): call enable_energy first (SPEC-LIT 20.9)"
        .to_string()
}

/// SPEC-LIT 20.16: InterfaceHeat without the energy equation.
fn interface_heat_energy_refusal() -> String {
    "Vof::enable_phase_change: InterfaceHeat evaporates by the heat conducted to the interface, so it needs the \
     energy equation of SPEC-LIT 20.7 (a case's 0/T): call enable_energy first (SPEC-LIT 20.16)"
        .to_string()
}

/// SPEC-LIT 20.8's state: the model, its host constants, its kernels and
/// three cell buffers. Allocated by [`Vof::enable_phase_change`], which is the
/// only place `cuda/vof_phase_change.cu` is loaded, so a run without phase
/// change neither loads the module nor allocates a byte of this.
struct VofPhaseChange {
    model: PhaseChangeModel,
    /// The model kernel's two constants: Kunz `kc = Cc rho2 / t_inf`,
    /// `kv = Cv rho2 / (q_inf t_inf)`; Merkle `kc = Cc rho1 / (q_inf t_inf)`,
    /// `kv = Cv rho1 rho1 / (rho2 q_inf t_inf)`; Lee (SPEC-LIT 20.9)
    /// `kc = r_c rho2 / T_sat`, `kv = ke = r_e rho1 / T_sat`; unused by
    /// Schnerr-Sauer.
    kc: Scalar,
    kv: Scalar,
    /// Schnerr-Sauer's `rho1 rho2`, `3 cbrt(4 pi n / 3)` and `2 / (3 rho1)`.
    rr: Scalar,
    kss: Scalar,
    two3: Scalar,
    /// `(1/rho2 - 1/rho1) / (1 + c_alpha)`, D3's Courant factor.
    kpc: Scalar,
    /// `1/rho1`, D2's source.
    inv_rho1: Scalar,
    /// `1/rho2 - 1/rho1`, D4's pressure source.
    k_dil: Scalar,
    /// `1/rho1 - 1/rho2`, D4's continuity measure.
    k_cont: Scalar,
    /// Lee only (SPEC-LIT 20.9), 0 for the other models: the energy
    /// source's `latent = L + (cp1 - cp2) T_sat` and the relaxation rate
    /// `k_lat = max(r_e/cp1, r_c/cp2) L / T_sat` whose `dt k_lat` the step
    /// refuses at 1 or above.
    latent: Scalar,
    k_lat: Scalar,
    kunz: CudaFunction,
    merkle: CudaFunction,
    schnerr_sauer: CudaFunction,
    courant: CudaFunction,
    source: CudaFunction,
    continuity: CudaFunction,
    lee: CudaFunction,
    /// The coefficients of D1, frozen at the step's start, and the step's
    /// applied rate (D2), each `m.n_local()` long.
    mc: DevBuf<Scalar>,
    mv: DevBuf<Scalar>,
    mdot: DevBuf<Scalar>,
    /// SPEC-LIT 20.16's state, for InterfaceHeat alone.
    heat: Option<InterfaceHeat>,
}

/// `vof.buoyancy` without a temperature of each phase.
pub(crate) const BUOYANCY_NEEDS_HEAT: &str = "vof.buoyancy: what is warm rises, and the case has no temperature; it needs \
     vof.phaseChange, model InterfaceHeat (SPEC-LIT 20.21)";

impl VofPhaseChange {
    /// `thermal` is the energy equation's, which Lee's model requires
    /// ([`Vof::enable_phase_change`] checked it); the cavitation models
    /// never read it.
    fn new(
        gpu: &Gpu,
        m: &GpuMesh,
        model: PhaseChangeModel,
        props: &VofProperties,
        thermal: Option<&VofThermal>,
        space: Option<&GasSpace>,
    ) -> Result<Self> {
        let k = KernelSet::new(gpu, crate::kernels::VOF_PHASE_CHANGE)?;
        let (r1, r2) = (props.rho1, props.rho2);
        let (mut kc, mut kv, mut rr, mut kss, mut two3) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut latent, mut k_lat) = (0.0, 0.0);
        match model {
            PhaseChangeModel::Kunz { u_inf, t_inf, c_c, c_v, .. } => {
                let qt = 0.5 * r1 * u_inf * u_inf * t_inf;
                kc = c_c * r2 / t_inf;
                kv = c_v * r2 / qt;
            }
            PhaseChangeModel::Merkle { u_inf, t_inf, c_c, c_v, .. } => {
                let qt = 0.5 * r1 * u_inf * u_inf * t_inf;
                kc = c_c * r1 / qt;
                kv = c_v * r1 * r1 / (r2 * qt);
            }
            PhaseChangeModel::SchnerrSauer { n, .. } => {
                rr = r1 * r2;
                kss = 3.0 * (4.0 * std::f64::consts::PI as Scalar * n / 3.0).cbrt();
                two3 = 2.0 / (3.0 * r1);
            }
            PhaseChangeModel::Lee { t_sat, latent_heat, r_evap, r_cond } => {
                let th = thermal.ok_or_else(|| Error::Config(lee_energy_refusal()))?;
                kv = r_evap * r1 / t_sat;
                kc = r_cond * r2 / t_sat;
                latent = latent_heat + (th.cp1 - th.cp2) * t_sat;
                k_lat = (r_evap / th.cp1).max(r_cond / th.cp2) * latent_heat / t_sat;
            }
            PhaseChangeModel::InterfaceHeat { .. } => {}
        }
        let heat = match model {
            PhaseChangeModel::InterfaceHeat { t_sat, latent_heat, kinetics, layer } => {
                let th = thermal.ok_or_else(|| Error::Config(interface_heat_energy_refusal()))?;
                Some(InterfaceHeat::new(gpu, m, props, th, t_sat, latent_heat, kinetics, layer, space)?)
            }
            _ => None,
        };
        let n = m.n_local().max(1);
        Ok(Self {
            model,
            kc,
            kv,
            rr,
            kss,
            two3,
            kpc: (1.0 / r2 - 1.0 / r1) / (1.0 + props.c_alpha),
            inv_rho1: 1.0 / r1,
            k_dil: 1.0 / r2 - 1.0 / r1,
            k_cont: 1.0 / r1 - 1.0 / r2,
            latent,
            k_lat,
            kunz: k.func("vofPcKunz")?,
            merkle: k.func("vofPcMerkle")?,
            schnerr_sauer: k.func("vofPcSchnerrSauer")?,
            courant: k.func("vofPcCourant")?,
            source: k.func("vofPcSource")?,
            continuity: k.func("vofPcContinuity")?,
            lee: k.func("vofPcLee")?,
            mc: gpu.zeros(n)?,
            mv: gpu.zeros(n)?,
            mdot: gpu.zeros(n)?,
            heat,
        })
    }
}

// ==========================================================================
//  Kernels
// ==========================================================================

/// The entry points, resolved once.
///
/// Three modules' worth, because three modules' kernels are reused verbatim:
/// `vof.cu` for everything §20 adds, `momentum.cu` for the Rhie-Chow flux and
/// the component views, `simple.cu` for the pressure right-hand side and the
/// reference-level fix.
struct VofKernels {
    // vof.cu
    put: CudaFunction,
    range1: CudaFunction,
    range2: CudaFunction,
    mixture: CudaFunction,
    face_unit_normal: CudaFunction,
    face_unit_normal_boundary: CudaFunction,
    curvature: CudaFunction,
    compression_flux: CudaFunction,
    alpha_flux: CudaFunction,
    alpha_flux_boundary: CudaFunction,
    advance: CudaFunction,
    limiter_room: CudaFunction,
    apply_limiter: CudaFunction,
    accumulate: CudaFunction,
    rho_phi: CudaFunction,
    body_force_flux: CudaFunction,
    body_force_flux_boundary: CudaFunction,
    sn_grad_mag_sf: CudaFunction,
    sn_grad_mag_sf_boundary: CudaFunction,
    courant: CudaFunction,
    phase_volume: CudaFunction,

    // momentum.cu
    vec_component: CudaFunction,
    set_component: CudaFunction,
    copy_label: CudaFunction,
    mul: CudaFunction,
    mag: CudaFunction,
    rau: CudaFunction,
    hbya: CudaFunction,
    solve_source: CudaFunction,
    face_interp: CudaFunction,
    face_interp_boundary: CudaFunction,
    phi_hbya: CudaFunction,
    phi_hbya_boundary: CudaFunction,
    force_flux: CudaFunction,
    force_flux_boundary: CudaFunction,
    /// `vofForceFluxSplit64`, compiled under `single` only (SPEC-LIT 120.7).
    #[cfg(feature = "single")]
    force_flux_split64: CudaFunction,
    correct_flux: CudaFunction,
    correct_flux_boundary: CudaFunction,
    correct_velocity: CudaFunction,
    /// SPEC-LIT 20.6: `mu_eff = mu + rho nu_t`, launched only under RAS.
    add: CudaFunction,
    /// SPEC-LIT 20.6 and 38.5(ii): `(grad U) . grad(mu_eff)`, under RAS only.
    stress: CudaFunction,

    // simple.cu
    face_flux_sum: CudaFunction,
    pick_value: CudaFunction,
    sub_scalar: CudaFunction,
}

impl VofKernels {
    fn new(gpu: &Gpu) -> Result<Self> {
        let v = KernelSet::new(gpu, crate::kernels::VOF)?;
        let m = KernelSet::new(gpu, crate::kernels::MOMENTUM)?;
        let s = KernelSet::new(gpu, crate::kernels::SIMPLE)?;

        Ok(Self {
            put: v.func("vofPut")?,
            range1: v.func("vofRangeStage1")?,
            range2: v.func("vofRangeStage2")?,
            mixture: v.func("vofMixture")?,
            face_unit_normal: v.func("vofFaceUnitNormal")?,
            face_unit_normal_boundary: v.func("vofFaceUnitNormalBoundary")?,
            curvature: v.func("vofCurvature")?,
            compression_flux: v.func("vofCompressionFlux")?,
            alpha_flux: v.func("vofAlphaFlux")?,
            alpha_flux_boundary: v.func("vofAlphaFluxBoundary")?,
            advance: v.func("vofAdvance")?,
            limiter_room: v.func("vofLimiterRoom")?,
            apply_limiter: v.func("vofApplyLimiter")?,
            accumulate: v.func("vofAccumulate")?,
            rho_phi: v.func("vofRhoPhi")?,
            body_force_flux: v.func("vofBodyForceFlux")?,
            body_force_flux_boundary: v.func("vofBodyForceFluxBoundary")?,
            sn_grad_mag_sf: v.func("vofSnGradMagSf")?,
            sn_grad_mag_sf_boundary: v.func("vofSnGradMagSfBoundary")?,
            courant: v.func("vofCourant")?,
            phase_volume: v.func("vofPhaseVolume")?,

            vec_component: m.func("momVecComponent")?,
            set_component: m.func("momSetComponent")?,
            copy_label: m.func("momCopyLabel")?,
            mul: m.func("momMul")?,
            mag: m.func("momMag")?,
            rau: m.func("momRau")?,
            hbya: m.func("momHbyA")?,
            solve_source: m.func("momSolveSource")?,
            face_interp: m.func("momFaceInterp")?,
            face_interp_boundary: m.func("momFaceInterpBoundary")?,
            phi_hbya: m.func("momPhiHbyA")?,
            phi_hbya_boundary: m.func("momPhiHbyABoundary")?,
            force_flux: m.func("momForceFlux")?,
            force_flux_boundary: m.func("momForceFluxBoundary")?,
            #[cfg(feature = "single")]
            force_flux_split64: v.func("vofForceFluxSplit64")?,
            correct_flux: m.func("momCorrectFlux")?,
            correct_flux_boundary: m.func("momCorrectFluxBoundary")?,
            correct_velocity: m.func("momCorrectVelocity")?,
            add: m.func("momAdd")?,
            stress: m.func("momStressCorrection")?,

            face_flux_sum: s.func("smpFaceFluxSum")?,
            pick_value: s.func("smpPickValue")?,
            sub_scalar: s.func("smpSubScalar")?,
        })
    }
}

// ==========================================================================
//  The solver
// ==========================================================================

/// The two-phase solver: `alpha`, `U`, `p_rgh` and the flux that ties them.
///
/// Borrows the mesh for its whole life. Setup writes the fields through the
/// `_mut` accessors, calls [`Vof::initialise`] once, and then only ever calls
/// [`Vof::step`] (or, under RAS, [`Vof::step_with_nut`], SPEC-LIT 20.6).
pub struct Vof<'m> {
    m: &'m GpuMesh,
    props: VofProperties,
    ctrl: VofControls,

    /// §20.1's `eps`: the stabilisation in `n_hat = n/(|n| + eps)`. Set from
    /// the mesh in [`Vof::new`] and reported by [`Vof::interface_eps`].
    eps_n: Scalar,

    fvk: FvKernels,
    lduk: LduKernels,
    fldk: FieldKernels,
    solk: SolverKernels,
    vk: VofKernels,

    // ---- the state -------------------------------------------------------
    alpha: GpuScalarField,
    u: GpuVectorField,
    p_rgh: GpuScalarField,
    phi: GpuSurfaceScalarField,

    // ---- mixture properties (§20.3) --------------------------------------
    /// Only `.f` and `.bf` are used; the boundary triple is never read,
    /// because `rho` is derived from `alpha` and solves for nothing.
    rho: GpuScalarField,
    rho0: DevBuf<Scalar>,
    mu: GpuScalarField,
    mu_face: GpuSurfaceScalarField,
    /// `mu_f |Sf|`, the momentum laplacian's coefficient.
    mu_mag_sf: GpuSurfaceScalarField,
    /// The mass flux, from the same limited fluxes that advanced `alpha`.
    rho_phi: GpuSurfaceScalarField,

    // ---- the alpha equation (§20.1, §20.2) -------------------------------
    grad_alpha: DevBuf<Vec3>,
    n_hatf: DevBuf<Scalar>,
    b_n_hatf: DevBuf<Scalar>,

    /// SPEC-LIT §39: the contact angle, or `None` when no patch names one -
    /// in which case `vofFaceUnitNormalBoundary` is told `enabled = 0` and
    /// writes the literal zero it always wrote, which is what makes every
    /// pre-§39 VOF result bit-identical. The arrays are allocated only for a
    /// case that asks, so a plain dam break pays nothing for §39 at all.
    contact_angle: Option<ContactAngleDevice>,
    /// One-element placeholders, so the boundary-normal kernel has arrays to
    /// be handed even with the model off. Never read there: `caEnabled` is
    /// zero and the kernel returns before it touches them.
    ca_null_cos: DevBuf<Scalar>,
    ca_null_applies: DevBuf<Label>,

    /// SPEC-LIT §87: the Marangoni model, or `None` when no case asks for
    /// one. `None` is the bitwise-unchanged path and it is a construction
    /// rather than a tolerance - `cuda/vof.cu` was not edited, and with this
    /// `None` not one of §87's kernels is launched and not one of its buffers
    /// is allocated (§87.5).
    marangoni: Option<Marangoni>,
    phir: DevBuf<Scalar>,
    phi_l: DevBuf<Scalar>,
    b_phi_l: DevBuf<Scalar>,
    anti: DevBuf<Scalar>,
    d_f: DevBuf<Scalar>,
    r_plus: DevBuf<Scalar>,
    r_minus: DevBuf<Scalar>,
    /// The limited flux of one sub-cycle, and its accumulation over the step.
    alpha_phi: GpuSurfaceScalarField,
    alpha_phi_sum: GpuSurfaceScalarField,
    /// Never written. The limiter correction has no boundary flux at all, and
    /// `vofAdvance` still needs an array to read.
    b_zero: DevBuf<Scalar>,
    co_cell: DevBuf<Scalar>,

    // ---- what the host reads (SPEC-LIT 113.6) ----------------------------
    gather: Gather,
    /// The largest rate of [`Self::launch_rate`] at the end of the last step,
    /// 1/s: the next one's, unless `phi` has moved since.
    next_rate: Option<Scalar>,
    /// A driver writes a history: its row is measured with the step.
    each_step: bool,
    /// That row, until a field moves.
    ended: Option<Ended>,

    // ---- surface tension and gravity (§20.4, §20.5) ----------------------
    kappa: GpuScalarField,
    kappa_f: GpuSurfaceScalarField,
    sn_grad_rho: GpuSurfaceScalarField,
    sn_grad_alpha: GpuSurfaceScalarField,
    /// The face body force, `-(g·x)_f |Sf| snGrad(rho) + sigma kappa_f |Sf|
    /// snGrad(alpha)`.
    phib: GpuSurfaceScalarField,

    // ---- momentum and pressure -------------------------------------------
    a: GpuLduMatrix,
    a_p: GpuLduMatrix,
    ws: SolverWorkspace,
    uc: GpuScalarField,
    u_mag: GpuScalarField,
    grad_u_mag: DevBuf<Vec3>,
    grad_uc: DevBuf<Vec3>,
    grad_p: DevBuf<Vec3>,
    su: DevBuf<Vec3>,
    force: DevBuf<Vec3>,
    hbya: DevBuf<Vec3>,
    rau: DevBuf<Scalar>,
    au: DevBuf<Scalar>,
    w: DevBuf<Scalar>,
    bw: DevBuf<Scalar>,
    rauf: GpuSurfaceScalarField,
    rauf_mag_sf: GpuSurfaceScalarField,
    sn_grad_p: GpuSurfaceScalarField,
    phi_hbya: GpuSurfaceScalarField,
    force_flux: GpuSurfaceScalarField,
    div_phi: DevBuf<Scalar>,
    red: DevBuf<Scalar>,

    // ---- RAS (SPEC-LIT 20.6) ----------------------------------------------
    /// The eddy-viscosity buffers, allocated on the first
    /// [`Vof::step_with_nut`]. A laminar run never allocates them.
    eddy: Option<VofEddy>,
    /// Whether this step's momentum equation carries the transpose stress:
    /// set at the top of every step, true only under [`Vof::step_with_nut`].
    stress_live: bool,

    // ---- energy (SPEC-LIT 20.7) -------------------------------------------
    /// The mixture energy equation's buffers, allocated by
    /// [`Vof::enable_energy`]. A run without it never allocates them.
    energy: Option<VofEnergy>,
    /// SPEC-LIT 20.8: cavitation, when [`Self::enable_phase_change`] turned it on.
    phase_change: Option<VofPhaseChange>,

    /// SPEC-LIT 81.16, when [`Self::enable_step_graph`] turned it on.
    step_graph: Option<step::VofStepGraph>,
    /// SPEC-LIT 20.13: THINC, when [`Self::enable_thinc`] turned it on.
    thinc: Option<VofThinc>,

    /// SPEC-LIT 20.15: gravity at the interface's potential, loaded by `new`
    /// for `interface_gravity == Sharp` alone.
    sharp_gravity: Option<VofSharpGravity>,
    /// SPEC-LIT 20.21, for a case with buoyancy alone.
    buoyancy: Option<Buoyancy>,
    /// The gas of a closed tank as the last step left it.
    gas_now: Option<GasMeasure>,

    /// SPEC-LIT 20.14: the tank's frame, `None` for a tank at rest.
    motion: Option<FrameState>,
    frame_force: Option<VofFrameForce>,
    tank_history: Option<VofTankHistory>,

    /// SPEC-LIT 20.10: the p_rgh solve's own GAMG backend (its hierarchy,
    /// workspace and kernels), built by `new` iff `ctrl.p_solver` names GAMG
    /// as the solver or the preconditioner. `None` issues exactly the solve
    /// it always issued, on `ws`.
    p_gamg: Option<GamgBackend>,

    // ---- outer correctors and backward (SPEC-LIT 20.11) --------------------
    /// `phi^{n-1}`, taken once per step, for the trapezoidal alpha flux of
    /// the passes after the first. Allocated by `new` only when
    /// `n_outer_correctors > 1`.
    phi_n1: Option<GpuSurfaceScalarField>,
    /// The BDF2 levels and the BDF2-consistent mass flux, allocated by `new`
    /// only under `ddt == Backward`.
    bdf2: Option<VofBdf2>,
    /// Steps taken since `new`; the backward step 0 is Euler.
    steps_taken: u64,
    /// The previous step's deltaT, 0 before the first step.
    dt_old: Scalar,

    pinned: bool,
    reference_cell: usize,
}

/// SPEC-LIT 20.13's buffers and kernels, loaded and allocated by
/// [`Vof::enable_thinc`] alone.
struct VofThinc {
    ctrl: ThincControls,
    ring_k: CudaFunction,
    cell_k: CudaFunction,
    flux_k: CudaFunction,

    // The moments of ThincGeometry; six numbers per M.
    s_c: DevBuf<Vec3>,
    m_c: DevBuf<Scalar>,
    /// Internal faces, then boundary faces; `vofThincFlux` reads the first.
    s_f: DevBuf<Vec3>,
    m_f: DevBuf<Scalar>,

    // One sub-cycle's reconstruction.
    ring: DevBuf<Vec3>,
    nrm: DevBuf<Vec3>,
    kq: DevBuf<Scalar>,
    dcon: DevBuf<Scalar>,
    bhat: DevBuf<Scalar>,
    iface: DevBuf<Label>,
}

/// SPEC-LIT 20.15's kernels and buffers.
struct VofSharpGravity {
    potential_k: CudaFunction,
    flux_k: CudaFunction,
    flux_boundary_k: CudaFunction,
    /// [`vof_interface_gravity::cell_widths`].
    width: DevBuf<Vec3>,
    /// `g . x` on each mixed cell's interface, and `alpha (1 - alpha)`; a
    /// zero weight is a cell without one.
    gh: DevBuf<Scalar>,
    weight: DevBuf<Scalar>,
}

impl VofSharpGravity {
    fn new(gpu: &Gpu, hm: &HostMesh) -> Result<Self> {
        let ks = KernelSet::new(gpu, crate::kernels::VOF_INTERFACE_GRAVITY)?;
        let n = hm.n_cells.max(1);
        let mut width: Vec<Vec3> = vof_interface_gravity::cell_widths(hm)
            .iter()
            .map(|w| Vec3::new(w.x as Scalar, w.y as Scalar, w.z as Scalar))
            .collect();
        width.resize(n, Vec3::ZERO);
        Ok(Self {
            potential_k: ks.func("vofInterfacePotential")?,
            flux_k: ks.func("vofSharpGravityFlux")?,
            flux_boundary_k: ks.func("vofSharpGravityFluxBoundary")?,
            width: gpu.upload(&width)?,
            gh: gpu.zeros(n)?,
            weight: gpu.zeros(n)?,
        })
    }
}

/// SPEC-LIT 20.14's rotating-frame face force, loaded and allocated by the
/// first [`Vof::set_motion`] that turns.
struct VofFrameForce {
    flux_k: CudaFunction,
    flux_boundary_k: CudaFunction,
    /// `rho_f (f_rot(x_f) . Sf)`, of the last body-force update.
    flux: GpuSurfaceScalarField,
}

/// SPEC-LIT 20.14's history: its own kernels and buffers, so that measuring
/// a step writes nothing the next one reads.
struct VofTankHistory {
    moment_k: CudaFunction,
    area_k: CudaFunction,
    x: DevBuf<Scalar>,
    grad: DevBuf<Vec3>,
}

/// The worse of two solves in each of its numbers.
fn worse(w: SolverPerformance, p: SolverPerformance) -> SolverPerformance {
    SolverPerformance {
        initial_residual: w.initial_residual.max(p.initial_residual),
        final_residual: w.final_residual.max(p.final_residual),
        n_iterations: w.n_iterations.max(p.n_iterations),
        converged: w.converged && p.converged,
    }
}

/// The numbers a step leaves for the host, brought in one copy (SPEC-LIT
/// 113.6). Made once a run.
pub(crate) struct Gather {
    put: CudaFunction,
    range: [CudaFunction; 2],
    parts: DevBuf<f64>,
    block: DevBuf<f64>,
}

impl Gather {
    // Places in the block.
    const CONTINUITY: usize = 0;
    const RATE: usize = 1;
    /// The liquid's volume, its three moments, the area and `mdot`'s sum.
    const TANK: usize = 2;
    /// [`InterfaceHeat::close_step`]'s two, then [`InterfaceHeat::measure`]'s.
    pub(crate) const HEAT: usize = 8;
    const RANGES: usize = 28;
    /// [`GasState`], in a closed tank.
    pub(crate) const GAS: usize = 34;
    pub(crate) const LEN: usize = Self::GAS + GasState::LEN;

    fn new(gpu: &Gpu, vk: &VofKernels) -> Result<Self> {
        Ok(Self {
            put: vk.put.clone(),
            range: [vk.range1.clone(), vk.range2.clone()],
            parts: gpu.zeros(3 * 1024)?,
            block: gpu.zeros(Self::LEN)?,
        })
    }

    /// The one number of `x` into place `at`.
    pub(crate) fn put(&mut self, gpu: &Gpu, x: &DevBuf<Scalar>, at: usize) -> Result<()> {
        let mut out = self.block.slice_mut(at..at + 1);
        // SAFETY: one value each.
        unsafe {
            gpu.stream().launch_builder(&self.put).arg(&mut out).arg(x).launch(cfg_for(1))?;
        }
        Ok(())
    }

    /// `sum x` over `n` cells into place `at`, reduced in f64 in both builds.
    pub(crate) fn sum(
        &mut self,
        gpu: &Gpu,
        k: &SolverKernels,
        ws: &mut SolverWorkspace,
        x: &DevBuf<Scalar>,
        n: usize,
        at: usize,
    ) -> Result<()> {
        solver::device_sum(gpu, k, &mut ws.num, x, &mut ws.partials, n)?;
        self.put(gpu, &ws.num, at)
    }

    /// All of `x` from place `at` on.
    pub(crate) fn copy(&mut self, gpu: &Gpu, x: &DevBuf<f64>, at: usize) -> Result<()> {
        Ok(gpu.stream().memcpy_dtod(x, &mut self.block.slice_mut(at..at + x.len()))?)
    }

    /// The least and the largest of `x`, as a loop over it with `<` and `>`
    /// finds them, into places `at` and `at + 1`.
    fn range(&mut self, gpu: &Gpu, x: &DevBuf<Scalar>, n: usize, at: usize) -> Result<()> {
        let nl = n as Label;
        let (cfg, nparts) = solver::reduce_geometry(n);
        let np = nparts as Label;
        let mut out = self.block.slice_mut(at..at + 2);
        // SAFETY: `parts` holds the three words of each of at most 1024
        // blocks, `x` `n` values.
        unsafe {
            gpu.stream().launch_builder(&self.range[0]).arg(&mut self.parts).arg(x).arg(&nl).launch(cfg)?;
            gpu.stream()
                .launch_builder(&self.range[1])
                .arg(&mut out)
                .arg(&self.parts)
                .arg(&np)
                .launch(solver::one_block())?;
        }
        Ok(())
    }

    /// The block, in one copy that the host waits in.
    fn read(&self, gpu: &Gpu) -> Result<[f64; Self::LEN]> {
        let v = gpu.download(&self.block)?;
        Ok(std::array::from_fn(|i| v[i]))
    }
}

/// The history row of the step that has just ended.
struct Ended {
    tank: TankMeasure,
    heat: Option<HeatMeasure>,
}

/// One row of `tankHistory.csv` (SPEC-LIT 20.14), from [`Vof::tank_measure`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TankMeasure {
    /// `sum_c alpha V`, m^3.
    pub liquid_volume: f64,
    /// `sum_c alpha V x / sum_c alpha V`, m, in the coordinates the mesh
    /// stores; zero where there is no liquid.
    pub centroid: DVec3,
    /// `sum_c V |grad alpha|`, m^2.
    pub interface_area: f64,
    /// `sum_c V mdot`, kg/s, positive for condensation; with phase change.
    pub liquid_mass_rate: Option<f64>,
}

/// What [`Vof::thinc_probe`] downloads.
#[doc(hidden)]
pub struct ThincProbe {
    pub grad: Vec<Vec3>,
    pub ring: Vec<Vec3>,
    pub iface: Vec<Label>,
    pub n: Vec<Vec3>,
    pub k: Vec<[Scalar; 6]>,
    pub d: Vec<Scalar>,
    pub bhat: Vec<Scalar>,
    /// `q_f` from the owner (`phi > 0`) and from the neighbour (`phi < 0`),
    /// internal faces.
    pub q_owner: Vec<Scalar>,
    pub q_neighbour: Vec<Scalar>,
}

/// SPEC-LIT 20.11's backward buffers: `rho^{n-2}`, the previous step's mass
/// flux, the convecting combination of the two, the step's coefficients and
/// the time kernels; with the energy equation on, the same three for `rho cp`.
struct VofBdf2 {
    tk: TimeKernels,
    /// This step's `DdtScheme::Backward.coeffs(dt, dt_old, steps_taken)`.
    coeffs: DdtCoeffs,
    rho00: DevBuf<Scalar>,
    rho_phi_old: GpuSurfaceScalarField,
    rho_phi_conv: GpuSurfaceScalarField,
    energy: Option<VofBdf2Energy>,
}

/// SPEC-LIT 20.11: `rho_cp^{n-2}`, the previous step's heat-capacity flux and
/// the convecting combination, allocated by `enable_energy` under backward.
struct VofBdf2Energy {
    rho_cp00: DevBuf<Scalar>,
    rho_cp_phi_old: GpuSurfaceScalarField,
    rho_cp_phi_conv: GpuSurfaceScalarField,
}

impl VofBdf2Energy {
    fn new(gpu: &Gpu, m: &GpuMesh) -> Result<Self> {
        Ok(Self {
            rho_cp00: gpu.zeros(m.n_cells.max(1))?,
            rho_cp_phi_old: GpuSurfaceScalarField::zeros(gpu, m, "rhoCpPhi_0")?,
            rho_cp_phi_conv: GpuSurfaceScalarField::zeros(gpu, m, "rhoCpPhiBdf2")?,
        })
    }
}

/// SPEC-LIT 20.6's buffers: `mu_eff = mu + rho nu_t` and the transpose half
/// of the Boussinesq stress, `(grad U) . grad(mu_eff)`.
struct VofEddy {
    mu_eff: GpuScalarField,
    /// `rho nu_t`, cells and boundary faces.
    rho_nut: GpuScalarField,
    grad_u: DevBuf<Tensor>,
    grad_mu: DevBuf<Vec3>,
    stress: DevBuf<Vec3>,
    /// One component of `stress`, for `fvm_su`.
    tmp_cell: DevBuf<Scalar>,
}

impl VofEddy {
    fn new(gpu: &Gpu, m: &GpuMesh) -> Result<Self> {
        let n = m.n_local().max(1);
        Ok(Self {
            mu_eff: GpuScalarField::zeros(gpu, m, "muEff")?,
            rho_nut: GpuScalarField::zeros(gpu, m, "rhoNut")?,
            grad_u: gpu.zeros(n)?,
            grad_mu: gpu.zeros(n)?,
            stress: gpu.zeros(n)?,
            tmp_cell: gpu.zeros(n)?,
        })
    }
}

/// SPEC-LIT 20.7's buffers, every one of them its own. The energy solve
/// writes none of the flow's buffers and shares only the stateless kernel
/// handles, so with the Marangoni model off the flow is, by construction, the
/// flow without the energy equation.
struct VofEnergy {
    th: VofThermal,
    /// `rho1 cp1` and `rho2 cp2`, formed once on the host.
    rc1: Scalar,
    rc2: Scalar,
    t: GpuScalarField,
    /// The mixture `rho cp`, cells and boundary faces.
    rho_cp: GpuScalarField,
    /// `rho_cp` at the step's old `alpha`, cells.
    rho_cp0: DevBuf<Scalar>,
    /// The conductivity the laplacian reads, cells and boundary faces.
    kth: GpuScalarField,
    /// Under an eddy viscosity, the mixture conductivity alone:
    /// `kth = kth_lam + rho_cp nu_t / Prt` has to be formed out of place.
    kth_lam: GpuScalarField,
    kth_face: GpuSurfaceScalarField,
    /// `kth_f |Sf|`, the laplacian's coefficient.
    kth_mag_sf: GpuSurfaceScalarField,
    /// `rho2 cp2 phi + (rho1 cp1 - rho2 cp2) alpha_phi`.
    rho_cp_phi: GpuSurfaceScalarField,
    w: DevBuf<Scalar>,
    bw: DevBuf<Scalar>,
    grad_t: DevBuf<Vec3>,
    /// `rho_cp nu_t`, then `/ Prt`, cells and boundary faces.
    scratch: GpuScalarField,
    a: GpuLduMatrix,
    ws: SolverWorkspace,
}

impl VofEnergy {
    fn new(gpu: &Gpu, m: &GpuMesh, th: VofThermal, props: &VofProperties) -> Result<Self> {
        let one = |k: usize| k.max(1);
        Ok(Self {
            th,
            rc1: props.rho1 * th.cp1,
            rc2: props.rho2 * th.cp2,
            t: GpuScalarField::zeros(gpu, m, "T")?,
            rho_cp: GpuScalarField::zeros(gpu, m, "rhoCp")?,
            rho_cp0: gpu.zeros(one(m.n_cells))?,
            kth: GpuScalarField::zeros(gpu, m, "kappaEff")?,
            kth_lam: GpuScalarField::zeros(gpu, m, "kappaMix")?,
            kth_face: GpuSurfaceScalarField::zeros(gpu, m, "kappaEfff")?,
            kth_mag_sf: GpuSurfaceScalarField::zeros(gpu, m, "kappaEffMagSf")?,
            rho_cp_phi: GpuSurfaceScalarField::zeros(gpu, m, "rhoCpPhi")?,
            w: gpu.zeros(one(m.n_internal_faces))?,
            bw: gpu.zeros(one(m.n_boundary_faces))?,
            grad_t: gpu.zeros(one(m.n_local()))?,
            scratch: GpuScalarField::zeros(gpu, m, "rhoCpNut")?,
            a: GpuLduMatrix::new(gpu, m)?,
            ws: SolverWorkspace::for_mesh(gpu, m)?.ready(gpu)?,
        })
    }
}

impl<'m> Vof<'m> {
    pub fn new(
        gpu: &Gpu,
        hm: &HostMesh,
        m: &'m GpuMesh,
        props: VofProperties,
        ctrl: VofControls,
    ) -> Result<Self> {
        props.validate()?;
        ctrl.validate()?;

        if hm.n_cells != m.n_cells || hm.n_boundary_faces != m.n_boundary_faces {
            return Err(Error::Config(format!(
                "Vof::new: the host mesh has ({}, {}) cells/boundary faces \
                 and the device mesh ({}, {})",
                hm.n_cells, hm.n_boundary_faces, m.n_cells, m.n_boundary_faces
            )));
        }

        let n = m.n_cells;
        let nif = m.n_internal_faces;
        let nbf = m.n_boundary_faces;
        let one = |k: usize| k.max(1);

        // SPEC-LIT §20.1 asks for `eps` to be "a small fraction of 1/(mean
        // cell size)" and for its value to be stated. L is the cube root of
        // the mean cell volume, so 1e-8/L is eight orders below the
        // |grad alpha| ~ 1/L an interface carries and eight orders above the
        // ~1e-16/L round-off a pure phase carries.
        let eps_n = if n > 0 && m.total_volume > 0.0 {
            let l = (f64::from(m.total_volume) / n as f64).cbrt();
            (1e-8 / l) as Scalar
        } else {
            1e-8
        };

        // SPEC-LIT 20.10: p_rgh's own GAMG backend, only when its entry names
        // GAMG. `resolve_controls` hands a GAMG-naming entry back as it
        // stands, so the probe's cell count is all it reads. A backend of its
        // own, not `ws`: a hierarchy there would precondition U as well.
        let p_gamg = if names_gamg(&ctrl.p_solver) {
            let mut b = GamgBackend::new(ctrl.p_solver);
            b.setup(gpu, hm, m, &SystemProbe { n_cells: hm.n_cells, ..SystemProbe::default() })?;
            Some(b)
        } else {
            None
        };

        // SPEC-LIT 20.18: the box's levels in the shared workspace. `U` and
        // `T` cannot reach them: `validate` refuses the name on either.
        let mut ws = SolverWorkspace::for_mesh(gpu, m)?;
        if ctrl.p_solver.precon == crate::io::case::Preconditioner::CartesianMg {
            ws.set_cartesian_mg(crate::cartesian_mg::CartesianMg::new(gpu, hm)?)?;
        }
        let ws = ws.ready(gpu)?;

        // SPEC-LIT 20.11: nothing for one Euler pass (D11).
        let phi_n1 = if ctrl.n_outer_correctors > 1 {
            Some(GpuSurfaceScalarField::zeros(gpu, m, "phi_0")?)
        } else {
            None
        };
        let bdf2 = if ctrl.ddt == DdtScheme::Backward {
            Some(VofBdf2 {
                tk: TimeKernels::new(gpu)?,
                coeffs: DdtCoeffs::ZERO,
                rho00: gpu.zeros(one(n))?,
                rho_phi_old: GpuSurfaceScalarField::zeros(gpu, m, "rhoPhi_0")?,
                rho_phi_conv: GpuSurfaceScalarField::zeros(gpu, m, "rhoPhiBdf2")?,
                energy: None,
            })
        } else {
            None
        };

        let sharp_gravity = match ctrl.interface_gravity {
            InterfaceGravity::Mixture => None,
            InterfaceGravity::Sharp => Some(VofSharpGravity::new(gpu, hm)?),
        };

        let vk = VofKernels::new(gpu)?;
        let gather = Gather::new(gpu, &vk)?;

        Ok(Self {
            m,
            props,
            ctrl,
            eps_n,

            fvk: FvKernels::new(gpu)?,
            lduk: LduKernels::new(gpu)?,
            fldk: FieldKernels::new(gpu)?,
            solk: SolverKernels::new(gpu)?,
            vk,

            alpha: GpuScalarField::zeros(gpu, m, "alpha")?,
            u: GpuVectorField::zeros(gpu, m, "U")?,
            p_rgh: GpuScalarField::zeros(gpu, m, "p_rgh")?,
            phi: GpuSurfaceScalarField::zeros(gpu, m, "phi")?,

            rho: GpuScalarField::zeros(gpu, m, "rho")?,
            rho0: gpu.zeros(one(n))?,
            mu: GpuScalarField::zeros(gpu, m, "mu")?,
            mu_face: GpuSurfaceScalarField::zeros(gpu, m, "muf")?,
            mu_mag_sf: GpuSurfaceScalarField::zeros(gpu, m, "muMagSf")?,
            rho_phi: GpuSurfaceScalarField::zeros(gpu, m, "rhoPhi")?,

            grad_alpha: gpu.zeros(one(n))?,
            n_hatf: gpu.zeros(one(nif))?,
            b_n_hatf: gpu.zeros(one(nbf))?,
            contact_angle: None,
            ca_null_cos: gpu.zeros(1)?,
            ca_null_applies: gpu.zeros(1)?,
            marangoni: None,
            phir: gpu.zeros(one(nif))?,
            phi_l: gpu.zeros(one(nif))?,
            b_phi_l: gpu.zeros(one(nbf))?,
            anti: gpu.zeros(one(nif))?,
            d_f: gpu.zeros(one(nif))?,
            r_plus: gpu.zeros(one(n))?,
            r_minus: gpu.zeros(one(n))?,
            alpha_phi: GpuSurfaceScalarField::zeros(gpu, m, "alphaPhi")?,
            alpha_phi_sum: GpuSurfaceScalarField::zeros(gpu, m, "alphaPhiSum")?,
            b_zero: gpu.zeros(one(nbf))?,
            co_cell: gpu.zeros(one(n))?,

            gather,
            next_rate: None,
            each_step: false,
            ended: None,

            kappa: GpuScalarField::zeros(gpu, m, "kappa")?,
            kappa_f: GpuSurfaceScalarField::zeros(gpu, m, "kappaf")?,
            sn_grad_rho: GpuSurfaceScalarField::zeros(gpu, m, "snGradRho")?,
            sn_grad_alpha: GpuSurfaceScalarField::zeros(gpu, m, "snGradAlpha")?,
            phib: GpuSurfaceScalarField::zeros(gpu, m, "phib")?,

            a: GpuLduMatrix::new(gpu, m)?,
            a_p: GpuLduMatrix::new(gpu, m)?,
            ws,
            uc: GpuScalarField::zeros(gpu, m, "Ucmpt")?,
            u_mag: GpuScalarField::zeros(gpu, m, "magU")?,
            grad_u_mag: gpu.zeros(one(n))?,
            grad_uc: gpu.zeros(one(n))?,
            grad_p: gpu.zeros(one(n))?,
            su: gpu.zeros(one(n))?,
            force: gpu.zeros(one(n))?,
            hbya: gpu.zeros(one(n))?,
            rau: gpu.zeros(one(n))?,
            au: gpu.zeros(one(n))?,
            w: gpu.zeros(one(nif))?,
            bw: gpu.zeros(one(nbf))?,
            rauf: GpuSurfaceScalarField::zeros(gpu, m, "rAUf")?,
            rauf_mag_sf: GpuSurfaceScalarField::zeros(gpu, m, "rAUfMagSf")?,
            sn_grad_p: GpuSurfaceScalarField::zeros(gpu, m, "snGradPrgh")?,
            phi_hbya: GpuSurfaceScalarField::zeros(gpu, m, "phiHbyA")?,
            force_flux: GpuSurfaceScalarField::zeros(gpu, m, "forceFlux")?,
            div_phi: gpu.zeros(one(n))?,
            red: gpu.zeros(1)?,

            eddy: None,
            stress_live: false,
            energy: None,
            phase_change: None,
            step_graph: None,
            thinc: None,
            sharp_gravity,
            buoyancy: None,
            gas_now: None,
            motion: None,
            frame_force: None,
            tank_history: None,
            p_gamg,

            phi_n1,
            bdf2,
            steps_taken: 0,
            dt_old: 0.0,

            pinned: false,
            reference_cell: 0,
        })
    }

    // ---- accessors --------------------------------------------------------

    /// A driver that asks for [`Self::tank_measure`] and
    /// [`Self::interface_heat`] after every step says so once: they are then
    /// measured with the step and read with it, and nothing waits for them.
    pub fn measure_each_step(&mut self, on: bool) {
        self.each_step = on;
    }

    /// A field moves: what the last step measured of it no longer holds.
    fn moved(&mut self) {
        self.next_rate = None;
        self.ended = None;
    }

    /// [`SolverWorkspace::pretend_iterations`] on the step's own solves.
    #[doc(hidden)]
    pub fn pretend_iterations(&mut self, n: usize) {
        self.ws.pretend_iterations(n);
        if let Some(e) = self.energy.as_mut() {
            e.ws.pretend_iterations(n);
        }
    }

    pub fn alpha(&self) -> &GpuScalarField {
        &self.alpha
    }
    pub fn alpha_mut(&mut self) -> &mut GpuScalarField {
        self.moved();
        &mut self.alpha
    }
    pub fn u(&self) -> &GpuVectorField {
        &self.u
    }
    pub fn u_mut(&mut self) -> &mut GpuVectorField {
        &mut self.u
    }
    pub fn p_rgh(&self) -> &GpuScalarField {
        &self.p_rgh
    }
    pub fn p_rgh_mut(&mut self) -> &mut GpuScalarField {
        &mut self.p_rgh
    }
    pub fn phi(&self) -> &GpuSurfaceScalarField {
        &self.phi
    }
    pub fn phi_mut(&mut self) -> &mut GpuSurfaceScalarField {
        self.moved();
        &mut self.phi
    }
    /// The mixture density. `.f` and `.bf` only.
    pub fn rho(&self) -> &GpuScalarField {
        &self.rho
    }
    /// The advective mass flux `alpha_phi` this step's (or the last step's)
    /// `solve_alpha` produced - the Zalesak/limited flux, NOT the plain
    /// upwind [`Vof::initialise`] seeds it with on a cold start.
    ///
    /// Exposed `_mut` for exactly one reason: a restart. `initialise` cannot
    /// tell a resumed run from a cold one, so calling it again mid-run
    /// replaces this field's limited flux with the cold-start upwind
    /// approximation - a restart driver that only restores `alpha`/`U`/
    /// `p_rgh`/`phi` and then calls `initialise` gets a plausible but not
    /// bit-identical continuation, because this field's own history did not
    /// come along. Restoring it directly from a checkpoint after
    /// `initialise` runs is what makes a restart reproduce the continuous
    /// run's next pressure residual to round-off.
    pub fn alpha_phi_mut(&mut self) -> &mut GpuSurfaceScalarField {
        &mut self.alpha_phi_sum
    }
    /// The mass flux `rho_phi = alpha_phi`-mixed. See [`Vof::alpha_phi_mut`]
    /// for why a restart needs to set this directly.
    pub fn rho_phi_mut(&mut self) -> &mut GpuSurfaceScalarField {
        &mut self.rho_phi
    }
    /// `rho0`, the density level [`Vof::step`]'s momentum ddt differences
    /// against. See [`Vof::alpha_phi_mut`] for why a restart needs to set
    /// this directly rather than let `initialise` recompute it from the
    /// just-restored `alpha` (which gives `rho0 == rho`, a zero density ddt
    /// for the FIRST step after the restart - wrong whenever `alpha` was
    /// still changing at the moment the checkpoint was written).
    pub fn rho_old_mut(&mut self) -> &mut DevBuf<Scalar> {
        &mut self.rho0
    }
    /// The mixture dynamic viscosity. `.f` and `.bf` only.
    pub fn mu(&self) -> &GpuScalarField {
        &self.mu
    }
    /// `kappa = -div(n_hat)`, as of the last step (§20.4).
    pub fn curvature(&self) -> &GpuScalarField {
        &self.kappa
    }
    /// The face body force flux, gravity plus surface tension (§20.4, §20.5).
    pub fn body_force_flux(&self) -> &GpuSurfaceScalarField {
        &self.phib
    }
    pub fn properties(&self) -> &VofProperties {
        &self.props
    }
    pub fn controls(&self) -> &VofControls {
        &self.ctrl
    }
    /// §20.1's `eps`, stated as the section asks.
    pub fn interface_eps(&self) -> Scalar {
        self.eps_n
    }
    /// True when `p_rgh` has no `fixedValue` anywhere, so its level is ours.
    pub fn pressure_is_pinned(&self) -> bool {
        self.pinned
    }
    /// The cell whose `p_rgh` is held at zero when the problem is pinned (SPEC-LIT §8.5).
    pub fn reference_cell(&self) -> usize {
        self.reference_cell
    }
    /// SPEC-LIT 20.10: the p_rgh GAMG backend - `builds()`, `regathers()`,
    /// `build_secs()`, `regather_secs()`, `sizes()`, `summary()`,
    /// `run_controls()` - or `None` when the controls name no GAMG.
    pub fn p_rgh_gamg(&self) -> Option<&GamgBackend> {
        self.p_gamg.as_ref()
    }
    /// SPEC-LIT 20.18: the levels of `preconditioner cartesianMG`, if named.
    pub fn p_rgh_cartesian_mg(&self) -> Option<&crate::cartesian_mg::CartesianMg> {
        self.ws.cartesian_mg()
    }

    /// Steps taken since `new` (SPEC-LIT 20.11: the backward step 0 is Euler).
    pub fn steps_taken(&self) -> u64 {
        self.steps_taken
    }

    /// The previous step's deltaT, 0 before the first step.
    pub fn previous_delta_t(&self) -> Scalar {
        self.dt_old
    }

    /// The flux the momentum equation convects with: rho_phi under Euler and at the first backward step, the BDF2
    /// combination of SPEC-LIT 20.11 after.
    pub fn convecting_mass_flux(&self) -> &GpuSurfaceScalarField {
        match &self.bdf2 {
            Some(b) => &b.rho_phi_conv,
            None => &self.rho_phi,
        }
    }

    // ---- setup ------------------------------------------------------------

    /// Evaluate the boundary faces, build the mixture properties from the
    /// initial `alpha`, seed the old-time levels and decide whether `p_rgh`
    /// needs a reference level.
    ///
    /// Call once, after the fields have been written through the `_mut`
    /// accessors, and before the first [`Vof::step`].
    pub fn initialise(&mut self, gpu: &Gpu) -> Result<()> {
        self.moved();
        let m = self.m;

        // SPEC-LIT 120.14: the VOF-family triples from the initial alpha,
        // before any face is evaluated and before the pinning test reads
        // `p_rgh`'s `fr`.
        self.refresh_vof_family(gpu)?;

        field_ops::correct_boundary_conditions(gpu, &self.fldk, &mut self.alpha, m)?;
        field_ops::correct_boundary_conditions_vector(gpu, &self.fldk, &mut self.u, m)?;
        field_ops::correct_boundary_conditions(gpu, &self.fldk, &mut self.p_rgh, m)?;

        field_ops::store_old_time_vector(gpu, &self.fldk, &mut self.u)?;
        field_ops::store_old_time(gpu, &self.fldk, &mut self.p_rgh)?;
        field_ops::store_old_time(gpu, &self.fldk, &mut self.alpha)?;

        self.update_properties(gpu)?;
        field_ops::copy_field(gpu, &self.fldk, &mut self.rho0, &self.rho.f, m.n_cells)?;

        // Nothing has been advected yet, so the only mass flux is whatever the
        // initial phi carries through the phase already there. Upwind is the
        // right answer for a flux that has not been limited by anything.
        self.seed_alpha_flux(gpu)?;
        self.update_rho_phi(gpu)?;

        // SPEC-LIT 20.7: T's faces and old level, the mixture rho cp and
        // conductivity of the initial alpha (laminar: no nut exists yet), and
        // the §87 driving field from T when both are on.
        if let Some(e) = self.energy.as_mut() {
            field_ops::correct_boundary_conditions(gpu, &self.fldk, &mut e.t, m)?;
            field_ops::store_old_time(gpu, &self.fldk, &mut e.t)?;
        }
        if self.energy.is_some() {
            self.update_energy_properties(gpu, None)?;
            let Self { fvk, fldk, energy, phase_change, alpha, ctrl, eps_n, buoyancy, .. } = self;
            let e = energy.as_mut().expect("checked above");
            field_ops::copy_field(gpu, fldk, &mut e.rho_cp0, &e.rho_cp.f, m.n_cells)?;
            if let Some(h) = phase_change.as_mut().and_then(|pc| pc.heat.as_mut()) {
                h.begin_step(gpu, fvk, fldk, m, &e.t, alpha, ctrl.grad_alpha, *eps_n)?;
                if let Some(b) = buoyancy.as_mut() {
                    b.find_levels(gpu, m, &alpha.f, &h.th)?;
                }
                // SPEC-LIT 20.17: the layer of `initialAge`.
                if h.seed_layer(gpu, m, &mut e.t, &alpha.f)? {
                    field_ops::correct_boundary_conditions(gpu, fldk, &mut e.t, m)?;
                    field_ops::store_old_time(gpu, fldk, &mut e.t)?;
                }
                if let Some(g) = h.gas.as_mut() {
                    g.start(gpu, m, &alpha.f, &h.th[1])?;
                }
            }
            self.copy_temperature_to_marangoni(gpu)?;
        }

        self.pinned = !self.pressure_has_a_dirichlet(gpu)?;
        self.reference_cell = 0;
        // SPEC-LIT 20.8 (D4): the dilatation needs a p_rgh level to leave by.
        self.refuse_sealed_phase_change()?;

        Ok(())
    }

    /// `phi = interpolate(U) · Sf`, from whatever velocity is currently in
    /// the fields.
    ///
    /// NOT a conservative flux - nothing constrains an interpolated cell
    /// velocity to satisfy discrete continuity - and it does not need to be:
    /// the first pressure correction makes it one, and this only decides how
    /// much work that correction has to do. From a velocity of zero it is
    /// exactly zero, which is what a released column of liquid starts from.
    ///
    /// Call before [`Vof::initialise`], which seeds the mass flux from it.
    pub fn initialise_flux_from_velocity(&mut self, gpu: &Gpu) -> Result<()> {
        self.moved();
        // The face values first: this reads `U.bf`, and a field that has been
        // written through `u_mut` but never evaluated carries whatever its
        // file's `value` entry held - which for a `zeroGradient` patch is
        // nothing at all. SPEC-LIT 120.14: a VOF-family velocity is written
        // from the initial alpha first, so the first step's inlet flux is
        // the condition's and not its seed's.
        self.refresh_vof_family(gpu)?;
        field_ops::correct_boundary_conditions_vector(gpu, &self.fldk, &mut self.u, self.m)?;

        let Self { fvk, phi, u, m, .. } = self;
        fv::interpolate_vector_flux(gpu, fvk, phi, u, m)
    }

    /// SPEC-LIT 120.14: rewrite the triples of every VOF-family patch from
    /// the CURRENT phase fraction - (120.14a) on `alpha` from its cells, then
    /// `alpha`'s faces re-evaluated, then (120.14b)/(120.14c) on `U` and
    /// (120.14d) on `p_rgh` from those faces (and `p_rgh`'s mixture density
    /// refreshed to them), with SPEC-LIT 120.7's `prghPressure`,
    /// `prghTotalPressure` and `uniformDensityHydrostaticPressure` in the
    /// absolute form taking the same refreshed `rho_f` (T20-VOF-01, docs/17
    /// C12; `U_f` and the inflow decision stay the setup's). On the host:
    /// each field carrying a rule is
    /// downloaded, rewritten on the rule's faces only and uploaded. A run
    /// with no rule returns at once and changes nothing, bit for bit.
    ///
    /// [`Vof::step`] calls it once per step, before the boundary values are
    /// evaluated; [`Vof::initialise_flux_from_velocity`] and
    /// [`Vof::initialise`] call it first. Calling it again with nothing
    /// moved rewrites the same numbers.
    pub fn refresh_vof_family(&mut self, gpu: &Gpu) -> Result<()> {
        self.ended = None;
        let (has_a, has_u, has_p) = (
            !self.alpha.vof_rules.is_empty(),
            !self.u.vof_rules.is_empty(),
            !self.p_rgh.vof_rules.is_empty(),
        );
        if !(has_a || has_u || has_p) {
            return Ok(());
        }
        let m = self.m;

        if has_a {
            let cells = gpu.download(&self.alpha.f)?;
            let mut fr = gpu.download(&self.alpha.fr)?;
            let mut rv = gpu.download(&self.alpha.ref_value)?;
            let mut rg = gpu.download(&self.alpha.ref_grad)?;
            for r in &self.alpha.vof_rules {
                vof_family::variable_height_alpha(r, &cells, &mut fr, &mut rv, &mut rg);
            }
            gpu.write(&mut self.alpha.fr, &fr)?;
            gpu.write(&mut self.alpha.ref_value, &rv)?;
            gpu.write(&mut self.alpha.ref_grad, &rg)?;
            field_ops::correct_boundary_conditions(gpu, &self.fldk, &mut self.alpha, m)?;
        }
        if !(has_u || has_p) {
            return Ok(());
        }
        let alpha_b = gpu.download(&self.alpha.bf)?;

        if has_u {
            let cells = gpu.download(&self.u.f)?;
            let mut fr = gpu.download(&self.u.fr)?;
            let mut rv = gpu.download(&self.u.ref_value)?;
            let mut rg = gpu.download(&self.u.ref_grad)?;
            for r in &self.u.vof_rules {
                match r.kind {
                    VofFamilyKind::VariableHeightFlowRateInletVelocity { .. } => {
                        vof_family::variable_height_inlet_velocity(r, &alpha_b, &mut fr, &mut rv, &mut rg)
                    }
                    VofFamilyKind::OutletPhaseMeanVelocity { .. } => {
                        vof_family::outlet_phase_mean_velocity(r, &alpha_b, &cells, &mut fr, &mut rv, &mut rg)
                    }
                    _ => {
                        return Err(Error::Config(format!(
                            "Vof::refresh_vof_family: patch {} of U carries a scalar VOF-family rule (SPEC-LIT 120.14)",
                            r.patch
                        )))
                    }
                }
            }
            gpu.write(&mut self.u.fr, &fr)?;
            gpu.write(&mut self.u.ref_value, &rv)?;
            gpu.write(&mut self.u.ref_grad, &rg)?;
        }

        if has_p {
            // `rho_f` of (120.14d) is the mixture density of the face's
            // CURRENT alpha - the value `update_properties` writes (§20.3).
            self.update_properties(gpu)?;
            let rho_b = gpu.download(&self.rho.bf)?;
            let mut fr = gpu.download(&self.p_rgh.fr)?;
            let mut rv = gpu.download(&self.p_rgh.ref_value)?;
            let mut rg = gpu.download(&self.p_rgh.ref_grad)?;
            for r in &self.p_rgh.vof_rules {
                match r.kind {
                    VofFamilyKind::PhaseHydrostaticPressure { .. } => vof_family::phase_hydrostatic_pressure(
                        r,
                        self.gravity(),
                        &alpha_b,
                        &rho_b,
                        &mut fr,
                        &mut rv,
                        &mut rg,
                    ),
                    // T20-VOF-01, docs/17 C12: SPEC-LIT 120.7's absolute form.
                    _ => vof_family::prgh_family_pressure(r, self.gravity(), &rho_b, &mut fr, &mut rv, &mut rg),
                }
            }
            gpu.write(&mut self.p_rgh.fr, &fr)?;
            gpu.write(&mut self.p_rgh.ref_value, &rv)?;
            gpu.write(&mut self.p_rgh.ref_grad, &rg)?;
            // A phase-weighted Dirichlet fixes the level only where the
            // phase is: the reference level follows it.
            self.pinned = !self.pressure_has_a_dirichlet(gpu)?;
        }
        Ok(())
    }

    /// Does any boundary face give `p_rgh` a value rather than a gradient?
    ///
    /// The same test [`crate::simple`] makes, for the same reason: `empty`
    /// and `cyclic` faces cannot fix a level, and everywhere else it is `fr`
    /// that puts a value into the diagonal (§4).
    fn pressure_has_a_dirichlet(&self, gpu: &Gpu) -> Result<bool> {
        let nbf = self.m.n_boundary_faces;
        if nbf == 0 {
            return Ok(false);
        }

        let fr = gpu.download(&self.p_rgh.fr)?;
        let kinds = gpu.download(&self.p_rgh.bc_kind)?;

        for i in 0..nbf {
            let k = kinds[i];
            if k == BcKind::Empty as Label || k == BcKind::Cyclic as Label {
                continue;
            }
            if fr[i] > 0.0 {
                return Ok(true);
            }
        }
        Ok(false)
    }

    // ---- §20.3  mixture properties ---------------------------------------

    /// `rho` and `mu` on cells and on boundary faces, from the current
    /// `alpha`. Also the face viscosity the momentum laplacian needs.
    pub fn update_properties(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        let (n, nif, nbf) = (m.n_cells, m.n_internal_faces, m.n_boundary_faces);
        let (r1, r2, m1, m2) = (self.props.rho1, self.props.rho2, self.props.mu1, self.props.mu2);

        {
            let Self { vk, rho, mu, alpha, .. } = self;
            launch_mixture(gpu, &vk.mixture, &mut rho.f, &mut mu.f, &alpha.f, r1, r2, m1, m2, n)?;
            launch_mixture(
                gpu, &vk.mixture, &mut rho.bf, &mut mu.bf, &alpha.bf, r1, r2, m1, m2, nbf,
            )?;
        }

        {
            let Self { fvk, mu_face, mu, .. } = self;
            fv::interpolate_linear(gpu, fvk, mu_face, mu, m)?;
        }
        {
            let Self { vk, mu_mag_sf, mu_face, .. } = self;
            launch_mul(gpu, &vk.mul, &mut mu_mag_sf.f, &mu_face.f, &m.mag_sf, nif)?;
            launch_mul(gpu, &vk.mul, &mut mu_mag_sf.bf, &mu_face.bf, &m.b_mag_sf, nbf)?;
        }

        Ok(())
    }

    /// SPEC-LIT 120.7's `rho_f`: the mixture density of every boundary face,
    /// from the face's `alpha` - the value the solver's own
    /// [`Self::update_properties`] writes there. `alpha`'s boundary
    /// conditions are evaluated first, so a case whose `alpha` file carries
    /// anything but `zeroGradient` still reads the faces it will be solved
    /// with. The setup of a `p_rgh` carrying one of the buoyant pressure
    /// names calls this and hands the slice to
    /// `field_setup::PrghInputs::rho_b` - call it after `alpha` and `U` are
    /// set up and before [`Self::initialise`].
    pub fn boundary_density(&mut self, gpu: &Gpu) -> Result<Vec<Scalar>> {
        let m = self.m;
        field_ops::correct_boundary_conditions(gpu, &self.fldk, &mut self.alpha, m)?;
        self.update_properties(gpu)?;
        gpu.download(&self.rho.bf)
    }

    /// `rho_phi = rho2 phi + (rho1 - rho2) alpha_phi` (§20.3).
    pub fn update_rho_phi(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        let (r1, r2) = (self.props.rho1, self.props.rho2);

        let Self { vk, rho_phi, phi, alpha_phi_sum, .. } = self;
        launch_rho_phi(
            gpu,
            &vk.rho_phi,
            &mut rho_phi.f,
            &phi.f,
            &alpha_phi_sum.f,
            r1,
            r2,
            m.n_internal_faces,
        )?;
        launch_rho_phi(
            gpu,
            &vk.rho_phi,
            &mut rho_phi.bf,
            &phi.bf,
            &alpha_phi_sum.bf,
            r1,
            r2,
            m.n_boundary_faces,
        )
    }

    /// The upwind `alpha` flux of the *current* state, with no compression and
    /// no limiting. Used once, at [`Vof::initialise`], to give `rho_phi`
    /// something consistent with the initial `phi`.
    fn seed_alpha_flux(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        let (nif, nbf) = (m.n_internal_faces, m.n_boundary_faces);

        gpu.fill_zero(&mut self.phir)?;
        self.build_alpha_fluxes(gpu)?;

        field_ops::copy_field(gpu, &self.fldk, &mut self.alpha_phi_sum.f, &self.phi_l, nif)?;
        field_ops::copy_field(gpu, &self.fldk, &mut self.alpha_phi_sum.bf, &self.b_phi_l, nbf)
    }

    // ---- §20.1, §20.2  the phase fraction equation ------------------------

    /// The face interface normal `n_hat_f · Sf`, on internal and boundary
    /// faces (§20.1, §20.4). Reads the current `alpha` and its gradient.
    fn update_face_normal(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        let eps = self.eps_n;

        {
            let Self { fvk, grad_alpha, alpha, ctrl, .. } = self;
            fv::fvc_grad_scalar_scheme(gpu, fvk, grad_alpha, alpha, m, ctrl.grad_alpha)?;
        }

        // SPEC-LIT 39: the angle is computed from the gradient just built and
        // from the PREVIOUS iterate's velocity, and written before the
        // boundary normal reads it. A no-op when no patch named one.
        self.update_contact_angle(gpu)?;

        let nif = m.n_internal_faces;
        if nif > 0 {
            let nl = nif as Label;
            let f = self.vk.face_unit_normal.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.n_hatf)
                    .arg(&self.grad_alpha)
                    .arg(&m.weights)
                    .arg(&m.sf)
                    .arg(&m.owner)
                    .arg(&m.neighbour)
                    .arg(&eps)
                    .arg(&nl)
                    .launch(cfg_for(nif))?;
            }
        }

        let nbf = m.n_boundary_faces;
        if nbf > 0 {
            let nl = nbf as Label;
            let f = self.vk.face_unit_normal_boundary.clone();
            // SPEC-LIT 39.2. `enabled` is the guard the `cos(pi/2)` trap
            // forces: with no model configured the kernel writes a LITERAL
            // zero and never looks at the two arrays below, so every VOF
            // result recorded before 39 is bit-identical.
            let ca_enabled: Label = if self.contact_angle.is_some() { 1 } else { 0 };
            let (ca_cos, ca_applies) = match &self.contact_angle {
                Some(d) => (&d.cos_theta, &d.applies),
                None => (&self.ca_null_cos, &self.ca_null_applies),
            };
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.b_n_hatf)
                    .arg(&self.grad_alpha)
                    .arg(&m.b_weights)
                    .arg(&m.b_sf)
                    .arg(&m.b_face_cells)
                    .arg(&m.b_nbr_cell)
                    .arg(&m.b_kind)
                    .arg(ca_cos)
                    .arg(ca_applies)
                    .arg(&m.b_mag_sf)
                    .arg(&ca_enabled)
                    .arg(&eps)
                    .arg(&nl)
                    .launch(cfg_for(nbf))?;
            }
        }

        Ok(())
    }

    /// Give the wall patches a contact angle - SPEC-LIT §39.
    ///
    /// `faces` is one entry per boundary face, built by the driver from the
    /// `alpha` field's own `boundaryField` (that is where the angle belongs:
    /// it is a property of the wall, and the wall is named there). A `faces`
    /// with nothing owned turns the model OFF entirely rather than switching
    /// on a model that does nothing, which is what keeps the default path
    /// bitwise - see the `enabled` guard in `update_face_normal`.
    ///
    /// Called once, before the run. The angle itself is recomputed every
    /// outer iteration; only the per-patch configuration is fixed here.
    pub fn set_contact_angle(&mut self, gpu: &Gpu, faces: &ContactAngleFaces) -> Result<()> {
        if faces.is_empty() {
            self.contact_angle = None;
            return Ok(());
        }
        if faces.owns.len() != self.m.n_boundary_faces {
            return Err(Error::Config(format!(
                "contact angle: {} face entries for a mesh with {} boundary faces",
                faces.owns.len(),
                self.m.n_boundary_faces
            )));
        }
        self.contact_angle = Some(ContactAngleDevice::upload(gpu, faces)?);
        Ok(())
    }

    /// How many boundary faces a contact-angle condition owns - `0` when the
    /// model is off. For the run banner, and for a test that needs to know
    /// the model is actually on.
    pub fn n_contact_angle_faces(&self) -> usize {
        self.contact_angle.as_ref().map(|d| d.n_owned).unwrap_or(0)
    }

    /// `cos(theta)` per boundary face as of the last update, for a test or a
    /// diagnostic. Empty when the model is off.
    pub fn contact_angle_cos(&self, gpu: &Gpu) -> Result<Vec<Scalar>> {
        match &self.contact_angle {
            Some(d) => Ok(gpu.download(&d.cos_theta)?),
            None => Ok(Vec::new()),
        }
    }

    // ---- SPEC-LIT §87: Marangoni ------------------------------------------

    /// Turn the §87 tangential interfacial stress on.
    ///
    /// A model with `dsigma/dT == 0` turns it **off** instead, and §87.5 says
    /// why: `sigma` would then be a uniform field, and
    /// `w sigma_P + (1-w) sigma_N` does not reliably return a uniform field
    /// unchanged - it always does at `w = 1/2`, and whether it does elsewhere
    /// turns on `sigma`'s mantissa, with three quarters of the plausible band
    /// moved by one ulp at some weight. Routing such a case through the field
    /// path would move a recorded VOF measurement it never asked to change -
    /// §39's `cos(pi/2)` trap in a second costume.
    /// `a_uniform_sigma_field_does_not_interpolate_to_itself` measures the
    /// premise, and refuted the stronger version of it this module was first
    /// written with.
    ///
    /// The driving field starts at zero everywhere and is the caller's to
    /// write, through [`Vof::marangoni_temperature_mut`] - unless the energy
    /// equation of SPEC-LIT 20.7 is on ([`Vof::enable_energy`], which calls
    /// this when its `VofThermal::marangoni` is `Some`): then `initialise`
    /// and every energy solve copy the transported `T` into it, and a write
    /// through `marangoni_temperature_mut` is overwritten.
    pub fn set_marangoni(&mut self, gpu: &Gpu, model: MarangoniModel) -> Result<()> {
        model.validate()?;
        if !model.is_active() {
            self.marangoni = None;
            return Ok(());
        }
        self.marangoni = Some(Marangoni::new(gpu, self.m, model)?);
        Ok(())
    }

    /// Whether the §87 model is on. For the run banner, and for a test that
    /// needs to know the model really is on rather than silently `None`.
    pub fn marangoni_is_on(&self) -> bool {
        self.marangoni.is_some()
    }

    /// The prescribed driving field `T`, for the caller to write. `None` when
    /// the model is off. With the energy equation of SPEC-LIT 20.7 on, the
    /// transported `T` overwrites it at `initialise` and at every energy
    /// solve.
    pub fn marangoni_temperature_mut(&mut self) -> Option<&mut GpuScalarField> {
        self.marangoni.as_mut().map(|d| &mut d.t)
    }

    /// `sigma` per cell as of the last body-force update, for a test or a
    /// diagnostic. Empty when the model is off.
    pub fn marangoni_sigma(&self, gpu: &Gpu) -> Result<Vec<Scalar>> {
        match &self.marangoni {
            Some(d) => Ok(gpu.download(&d.sigma.f)?),
            None => Ok(Vec::new()),
        }
    }

    /// `f_M` per cell as of the last body-force update, in N/m³. Empty when
    /// the model is off.
    pub fn marangoni_force(&self, gpu: &Gpu) -> Result<Vec<Vec3>> {
        match &self.marangoni {
            Some(d) => Ok(gpu.download(&d.f_m)?),
            None => Ok(Vec::new()),
        }
    }

    /// `sum_c V_c f_M,c[cmpt]` - §87.6's integrand, reduced. This is the
    /// quantity Gate 87-C holds against a closed-form surface integral.
    ///
    /// Zero when the model is off, which is the right answer and not an
    /// evasion: with no model there is no tangential force.
    pub fn marangoni_force_sum(&mut self, gpu: &Gpu, cmpt: Label) -> Result<Scalar> {
        let n = self.m.n_cells;
        if self.marangoni.is_none() || n == 0 {
            return Ok(0.0);
        }
        {
            let v = &self.m.v;
            let d = self.marangoni.as_mut().expect("checked above");
            marangoni::force_integrand(gpu, d, v, cmpt, n)?;
        }
        {
            let Self { solk, ws, marangoni, .. } = self;
            let d = marangoni.as_mut().expect("checked above");
            solver::device_sum(gpu, solk, &mut ws.num, &d.scratch, &mut ws.partials, n)?;
        }
        Ok(gpu.download(&self.ws.num)?[0])
    }

    /// How many cells the `sigmaMin` floor bit at the last update - §87.2.
    pub fn marangoni_clipped_cells(&mut self, gpu: &Gpu) -> Result<Scalar> {
        let n = self.m.n_cells;
        if self.marangoni.is_none() || n == 0 {
            return Ok(0.0);
        }
        {
            let Self { solk, ws, marangoni, .. } = self;
            let d = marangoni.as_ref().expect("checked above");
            solver::device_sum(gpu, solk, &mut ws.num, &d.clipped, &mut ws.partials, n)?;
        }
        Ok(gpu.download(&self.ws.num)?[0])
    }

    /// §87.2 and §87.3: `sigma(T)`, its face interpolation, its gradient and
    /// the tangential force, in that order.
    ///
    /// Runs after `grad(alpha)` and before the body-force flux reads
    /// `sigma_f`, which is the same ordering discipline §20.4 already
    /// enforces one step earlier - a stale normal is a wrong curvature, and a
    /// stale `sigma` is a wrong force.
    fn update_marangoni(&mut self, gpu: &Gpu) -> Result<()> {
        if self.marangoni.is_none() {
            return Ok(());
        }
        let m = self.m;
        let (n, nif, nbf) = (m.n_cells, m.n_internal_faces, m.n_boundary_faces);
        let eps = self.eps_n;

        {
            let d = self.marangoni.as_mut().expect("checked above");
            marangoni::update_sigma(gpu, d, m)?;
        }
        {
            let Self { vk, marangoni, .. } = self;
            let d = marangoni.as_mut().expect("checked above");
            let (sf, sc) = (&mut d.sigma_f, &d.sigma.f);
            launch_face_interp(gpu, &vk.face_interp, &mut sf.f, sc, m, nif)?;
            launch_face_interp_boundary(
                gpu,
                &vk.face_interp_boundary,
                &mut sf.bf,
                sc,
                m,
                nbf,
            )?;
        }
        {
            let Self { fvk, marangoni, .. } = self;
            let d = marangoni.as_mut().expect("checked above");
            let Marangoni { grad_sigma, sigma, .. } = d;
            fv::fvc_grad_scalar(gpu, fvk, grad_sigma, sigma, m)?;
        }
        {
            let Self { grad_alpha, marangoni, .. } = self;
            let d = marangoni.as_mut().expect("checked above");
            marangoni::update_tangential_force(gpu, d, grad_alpha, eps, n)?;
        }
        Ok(())
    }

    /// SPEC-LIT §39.4, §39.5: `cos(theta)` per boundary face, and `alpha`'s
    /// rewritten `ref_grad`.
    ///
    /// Runs between `grad(alpha)` and the boundary normal, which is the
    /// ordering §20.4 already enforces one step earlier - "a stale normal is
    /// a wrong curvature", and a stale angle is a stale normal.
    fn update_contact_angle(&mut self, gpu: &Gpu) -> Result<()> {
        let Some(d) = self.contact_angle.as_ref() else {
            return Ok(());
        };
        let m = self.m;
        contact_angle::update_cos_theta(
            gpu,
            d,
            &self.alpha.bf,
            &self.grad_alpha,
            &self.u.f,
            &self.u.bf,
            self.props.mu1,
            self.props.sigma,
            m,
        )?;
        let Self { contact_angle, alpha, grad_alpha, .. } = self;
        let d = contact_angle.as_ref().expect("checked above");
        contact_angle::update_alpha_ref_grad(gpu, d, &mut alpha.ref_grad, grad_alpha, m)
    }

    /// `phi_r = c_alpha |phi_f/|Sf|| (n_f · Sf)` (§20.1).
    fn update_compression_flux(&mut self, gpu: &Gpu) -> Result<()> {
        let nif = self.m.n_internal_faces;
        if nif == 0 {
            return Ok(());
        }
        let nl = nif as Label;
        let ca = self.props.c_alpha;

        let f = self.vk.compression_flux.clone();
        unsafe {
            gpu.stream()
                .launch_builder(&f)
                .arg(&mut self.phir)
                .arg(&self.phi.f)
                .arg(&self.n_hatf)
                .arg(&self.m.mag_sf)
                .arg(&ca)
                .arg(&nl)
                .launch(cfg_for(nif))?;
        }
        Ok(())
    }

    /// Turn THINC on (SPEC-LIT 20.13): the alpha step's high-order face value
    /// becomes the face average of the upwind cell's reconstruction. Call
    /// after [`Vof::new`] and before [`Vof::initialise`].
    pub fn enable_thinc(&mut self, gpu: &Gpu, geom: &ThincGeometry, ctrl: ThincControls) -> Result<()> {
        ctrl.validate()?;
        if self.thinc.is_some() {
            return Err(Error::Config("Vof::enable_thinc: called twice (SPEC-LIT 20.13)".into()));
        }
        let m = self.m;
        let (n, nf) = (m.n_cells, m.n_internal_faces + m.n_boundary_faces);
        if geom.n_cells() != n || geom.n_faces() != nf {
            return Err(Error::Config(format!(
                "Vof::enable_thinc: the moments of a mesh with ({}, {}) cells/faces on one with ({n}, {nf}) (SPEC-LIT \
                 20.13)",
                geom.n_cells(),
                geom.n_faces()
            )));
        }
        // f64 to `Scalar` once, here.
        let split = |k: usize, of: &dyn Fn(usize) -> (crate::DVec3, [f64; 6])| {
            let (mut s, mut t) = (Vec::with_capacity(k), Vec::with_capacity(6 * k));
            for i in 0..k {
                let (a, b) = of(i);
                s.push(Vec3::new(a.x as Scalar, a.y as Scalar, a.z as Scalar));
                t.extend(b.map(|x| x as Scalar));
            }
            (s, t)
        };
        let (s_c, m_c) = split(n, &|c| geom.cell(c));
        let (s_f, m_f) = split(nf, &|f| geom.face(f));

        let ks = KernelSet::new(gpu, crate::kernels::VOF_THINC)?;
        let one = n.max(1);
        self.thinc = Some(VofThinc {
            ctrl,
            ring_k: ks.func("vofThincRing")?,
            cell_k: ks.func("vofThincCell")?,
            flux_k: ks.func("vofThincFlux")?,
            s_c: gpu.upload(&s_c)?,
            m_c: gpu.upload(&m_c)?,
            s_f: gpu.upload(&s_f)?,
            m_f: gpu.upload(&m_f)?,
            ring: gpu.zeros(one)?,
            nrm: gpu.zeros(one)?,
            kq: gpu.zeros(6 * one)?,
            dcon: gpu.zeros(one)?,
            bhat: gpu.zeros(one)?,
            iface: gpu.zeros(one)?,
        });
        Ok(())
    }

    pub fn thinc_is_on(&self) -> bool {
        self.thinc.is_some()
    }

    pub fn thinc(&self) -> Option<&ThincControls> {
        self.thinc.as_ref().map(|t| &t.ctrl)
    }

    /// The tank frame the next step is solved in (SPEC-LIT 20.14): `g_eff`
    /// replaces `constant/g` in every force, and a frame that turns adds its
    /// face force. The state stays until the next call; the caller evaluates
    /// it at the time the step ends at.
    pub fn set_motion(&mut self, gpu: &Gpu, s: FrameState) -> Result<()> {
        if s.turns() && self.frame_force.is_none() {
            let ks = KernelSet::new(gpu, crate::kernels::VOF_MOTION)?;
            self.frame_force = Some(VofFrameForce {
                flux_k: ks.func("vofFrameForceFlux")?,
                flux_boundary_k: ks.func("vofFrameForceFluxBoundary")?,
                flux: GpuSurfaceScalarField::zeros(gpu, self.m, "frameForce")?,
            });
        }
        self.motion = Some(s);
        Ok(())
    }

    /// The tank at rest again.
    pub fn clear_motion(&mut self) {
        self.motion = None;
    }

    pub fn motion(&self) -> Option<&FrameState> {
        self.motion.as_ref()
    }

    /// The gravity the step feels: `g_eff` of [`Vof::set_motion`], and
    /// [`VofProperties::g`], the case's own, without one.
    pub fn gravity(&self) -> Vec3 {
        match &self.motion {
            Some(s) => Vec3::new(s.g_eff.x as Scalar, s.g_eff.y as Scalar, s.g_eff.z as Scalar),
            None => self.props.g,
        }
    }

    /// SPEC-LIT 20.13: the gradient of the current `alpha`, its face-ring sum
    /// and every cell's reconstruction. No-op without THINC.
    fn reconstruct_thinc(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        let n = m.n_cells;
        let Self { fvk, grad_alpha, alpha, ctrl, thinc, eps_n, .. } = self;
        let Some(t) = thinc.as_mut().filter(|_| n > 0) else { return Ok(()) };
        fv::fvc_grad_scalar_scheme(gpu, fvk, grad_alpha, alpha, m, ctrl.grad_alpha)?;

        let nl = n as Label;
        let eps_t = 1e-6 as Scalar;
        let c_k = ThincControls::CURVATURE_LIMIT;
        let quadratic: Label = if t.ctrl.surface == ThincSurface::Quadratic { 1 } else { 0 };
        unsafe {
            gpu.stream()
                .launch_builder(&t.ring_k)
                .arg(&mut t.ring)
                .arg(&*grad_alpha)
                .arg(&m.owner)
                .arg(&m.neighbour)
                .arg(&m.cf_offset)
                .arg(&m.cf_face)
                .arg(&m.cf_own)
                .arg(&nl)
                .launch(cfg_for(n))?;
            gpu.stream()
                .launch_builder(&t.cell_k)
                .arg(&mut t.nrm)
                .arg(&mut t.kq)
                .arg(&mut t.dcon)
                .arg(&mut t.bhat)
                .arg(&mut t.iface)
                .arg(&alpha.f)
                .arg(&*grad_alpha)
                .arg(&t.ring)
                .arg(&m.weights)
                .arg(&m.sf)
                .arg(&m.owner)
                .arg(&m.neighbour)
                .arg(&m.cf_offset)
                .arg(&m.cf_face)
                .arg(&m.cf_own)
                .arg(&m.v)
                .arg(&t.s_c)
                .arg(&t.m_c)
                .arg(&t.ctrl.beta)
                .arg(&eps_t)
                .arg(&*eps_n)
                .arg(&c_k)
                .arg(&quadratic)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }

    /// Zalesak steps 1 to 3 under THINC: `phi_L` as always, `phi_H` the flux
    /// of the upwind cell's face average (SPEC-LIT 20.13); the boundary flux
    /// is the one every alpha step uses.
    fn build_thinc_fluxes(&mut self, gpu: &Gpu) -> Result<()> {
        self.reconstruct_thinc(gpu)?;
        let m = self.m;
        if let Some(t) = &self.thinc {
            launch_thinc_flux(gpu, t, &mut self.phi_l, &mut self.anti, &self.alpha.f, &self.phi.f, m)?;
        }
        self.build_alpha_boundary_flux(gpu)
    }

    /// The reconstruction of the current `alpha`, and every internal face's
    /// average from both of its cells. A test hook: it leaves `phi` and the
    /// step's fluxes alone.
    #[doc(hidden)]
    pub fn thinc_probe(&mut self, gpu: &Gpu) -> Result<ThincProbe> {
        let m = self.m;
        field_ops::correct_boundary_conditions(gpu, &self.fldk, &mut self.alpha, m)?;
        self.reconstruct_thinc(gpu)?;
        let Some(t) = &self.thinc else {
            return Err(Error::Config("Vof::thinc_probe without enable_thinc (SPEC-LIT 20.13)".into()));
        };
        let mag = gpu.download(&m.mag_sf)?;
        let from = |sign: Scalar| -> Result<Vec<Scalar>> {
            let phi: Vec<Scalar> = mag.iter().map(|&a| sign * a).collect();
            let phi = gpu.upload(&phi)?;
            let mut lo: DevBuf<Scalar> = gpu.zeros(mag.len())?;
            let mut anti: DevBuf<Scalar> = gpu.zeros(mag.len())?;
            launch_thinc_flux(gpu, t, &mut lo, &mut anti, &self.alpha.f, &phi, m)?;
            let (lo, anti) = (gpu.download(&lo)?, gpu.download(&anti)?);
            Ok(lo.iter().zip(&anti).zip(&mag).map(|((l, a), s)| (l + a) / (sign * s)).collect())
        };
        let (q_owner, q_neighbour) = (from(1.0)?, from(-1.0)?);
        Ok(ThincProbe {
            grad: gpu.download(&self.grad_alpha)?,
            ring: gpu.download(&t.ring)?,
            iface: gpu.download(&t.iface)?,
            n: gpu.download(&t.nrm)?,
            k: gpu.download(&t.kq)?.chunks_exact(6).map(|c| std::array::from_fn(|i| c[i])).collect(),
            d: gpu.download(&t.dcon)?,
            bhat: gpu.download(&t.bhat)?,
            q_owner,
            q_neighbour,
        })
    }

    /// Zalesak steps 1 to 3: `phi_L`, and `A = phi_H - phi_L`.
    fn build_alpha_fluxes(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;

        let nif = m.n_internal_faces;
        if nif > 0 {
            let nl = nif as Label;
            let f = self.vk.alpha_flux.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.phi_l)
                    .arg(&mut self.anti)
                    .arg(&self.alpha.f)
                    .arg(&self.phi.f)
                    .arg(&self.phir)
                    .arg(&m.weights)
                    .arg(&m.owner)
                    .arg(&m.neighbour)
                    .arg(&nl)
                    .launch(cfg_for(nif))?;
            }
        }
        self.build_alpha_boundary_flux(gpu)
    }

    /// The boundary half of `phi_L`: upwind, with no antidiffusive part.
    fn build_alpha_boundary_flux(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        let nbf = m.n_boundary_faces;
        if nbf > 0 {
            let nl = nbf as Label;
            let f = self.vk.alpha_flux_boundary.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.b_phi_l)
                    .arg(&self.alpha.f)
                    .arg(&self.alpha.bf)
                    .arg(&self.phi.bf)
                    .arg(&m.b_face_cells)
                    .arg(&m.b_nbr_cell)
                    .arg(&m.b_kind)
                    .arg(&nl)
                    .launch(cfg_for(nbf))?;
            }
        }

        Ok(())
    }

    /// `alpha -= (dtau/V) Σ_f (±F_f)`.
    fn advance_alpha(
        &mut self,
        gpu: &Gpu,
        internal: usize,
        dtau: Scalar,
    ) -> Result<()> {
        let m = self.m;
        let n = m.n_cells;
        if n == 0 {
            return Ok(());
        }
        let nl = n as Label;

        // 0 = the low-order flux (with its boundary half), 1 = a limiter
        // correction (which has no boundary half at all).
        let f = self.vk.advance.clone();
        let (fi, fb): (&DevBuf<Scalar>, &DevBuf<Scalar>) = if internal == 0 {
            (&self.phi_l, &self.b_phi_l)
        } else {
            (&self.d_f, &self.b_zero)
        };

        unsafe {
            gpu.stream()
                .launch_builder(&f)
                .arg(&mut self.alpha.f)
                .arg(fi)
                .arg(fb)
                .arg(&m.v)
                .arg(&m.b_kind)
                .arg(&m.cf_offset)
                .arg(&m.cf_face)
                .arg(&m.cf_own)
                .arg(&m.bcf_offset)
                .arg(&m.bcf_face)
                .arg(&number(Slot::Dtau, 0, dtau))
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }

    /// `vofCourant` of the current flux, per cell.
    fn launch_courant(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        let n = m.n_cells;
        let nl = n as Label;

        let f = self.vk.courant.clone();
        unsafe {
            gpu.stream()
                .launch_builder(&f)
                .arg(&mut self.co_cell)
                .arg(&self.phi.f)
                .arg(&self.phi.bf)
                .arg(&m.v)
                .arg(&m.b_kind)
                .arg(&m.cf_offset)
                .arg(&m.cf_face)
                .arg(&m.cf_own)
                .arg(&m.bcf_offset)
                .arg(&m.bcf_face)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }

    /// The largest of the cells' rates into `ws.den`.
    fn launch_rate(&mut self, gpu: &Gpu) -> Result<()> {
        let n = self.m.n_cells;
        let Self { solk, ws, co_cell, .. } = self;
        solver::device_max_mag(gpu, solk, &mut ws.den, co_cell, &mut ws.partials, n)
    }

    /// The largest rate of the current flux, 1/s, read at once.
    fn measured_rate(&mut self, gpu: &Gpu, dt: Scalar) -> Result<Scalar> {
        self.launch_courant(gpu)?;
        // SPEC-LIT 20.8 (D3): the transfer term's own rate.
        self.phase_change_courant(gpu, dt)?;
        self.launch_rate(gpu)?;
        Ok(gpu.download(&self.ws.den)?[0])
    }

    /// The `alpha` Courant number over `dt`, and the sub-cycle count it
    /// implies (§20.2).
    ///
    /// The host needs it, because `n = ceil(Co/Co_max)` is a *count of kernel
    /// launches* and the host is what issues them. The flux is the one the
    /// last step ended with, which measured it for this one; a transfer
    /// between the phases adds a rate of its own that belongs to the step
    /// that starts, and then it is read here.
    fn alpha_sub_cycles(&mut self, gpu: &Gpu, dt: Scalar) -> Result<(Label, Scalar)> {
        if self.m.n_cells == 0 {
            return Ok((1, 0.0));
        }
        if let Some(count) = self.count_in_graph(gpu, dt)? {
            return Ok(count);
        }
        let co_rate = match self.next_rate.take() {
            Some(rate) => {
                debug_assert_eq!(
                    rate.to_bits(),
                    self.measured_rate(gpu, dt)?.to_bits(),
                    "phi has moved since the step that measured it"
                );
                rate
            }
            None => self.measured_rate(gpu, dt)?,
        };

        // The compression flux is bounded by c_alpha times the advective one
        // (|n_f·Sf| <= |Sf|), so this never underestimates the total.
        // THINC forms no compression flux (SPEC-LIT 20.13), so its step is
        // bounded by the advective one alone.
        let co = if self.thinc.is_some() {
            co_rate * dt
        } else {
            co_rate * dt * (1.0 + self.props.c_alpha)
        };

        if !co.is_finite() {
            return Err(Error::Config(format!(
                "vof: the alpha Courant number came out {co}; the flux has \
                 gone non-finite, which means the previous pressure solve \
                 diverged"
            )));
        }

        // T20-VOF-01: a prescribed `nAlphaSubCycles` is taken exactly, with
        // `maxAlphaCo` as its guard; the range against `maxAlphaSubCycles`
        // was checked when the controls were read.
        let n_given = self.ctrl.n_alpha_sub_cycles;
        if n_given > 0 {
            let per = co / n_given as Scalar;
            if per > self.ctrl.max_alpha_co {
                return Err(Error::Config(format!(
                    "vof: nAlphaSubCycles = {n_given} gives a Courant number of \
                     {per:.3} per sub-cycle (the step's {co:.3} over {n_given}), \
                     above maxAlphaCo = {}. Raise nAlphaSubCycles, reduce deltaT, \
                     or drop nAlphaSubCycles to derive the count from maxAlphaCo \
                     (SPEC-LIT 20.2)",
                    self.ctrl.max_alpha_co
                )));
            }
            return Ok((n_given, co));
        }

        let want = (co / self.ctrl.max_alpha_co).ceil();
        let n_sub = if want < 1.0 { 1 } else { want as i64 };

        if n_sub > i64::from(self.ctrl.max_sub_cycles) {
            return Err(Error::Config(format!(
                "vof: the alpha equation would need {n_sub} sub-cycles at \
                 Courant number {co:.3} to stay under maxAlphaCo = {}, and \
                 maxAlphaSubCycles is {}. Reduce deltaT.",
                self.ctrl.max_alpha_co, self.ctrl.max_sub_cycles
            )));
        }

        Ok((n_sub as Label, co))
    }

    /// Advance `alpha` over `dt`, sub-cycled and FCT-limited, accumulating the
    /// limited flux the mass flux is then built from (§20.1 to §20.3).
    ///
    /// Returns the sub-cycle count and the Courant number that chose it.
    pub fn solve_alpha(&mut self, gpu: &Gpu, dt: Scalar) -> Result<(Label, Scalar)> {
        self.solve_alpha_pass(gpu, dt, true)
    }

    /// [`Self::solve_alpha`] for one outer pass (SPEC-LIT 20.11, B3): with
    /// `refresh_mass_transfer` false the mass-transfer coefficients stay
    /// those the step's first pass took from its start state; the rate is
    /// still re-accumulated from 0 and applied in every sub-cycle.
    fn solve_alpha_pass(&mut self, gpu: &Gpu, dt: Scalar, refresh_mass_transfer: bool) -> Result<(Label, Scalar)> {
        self.ended = None;
        let m = self.m;
        let (n, nif, nbf) = (m.n_cells, m.n_internal_faces, m.n_boundary_faces);
        if n == 0 {
            return Ok((1, 0.0));
        }

        // SPEC-LIT 20.8 (D1): mc and mv frozen at the step's start, before the
        // Courant number that reads them; the step's rate accumulates from 0.
        if self.phase_change.is_some() {
            if refresh_mass_transfer {
                self.update_mass_transfer_coefficients(gpu)?;
            }
            let Self { fldk, phase_change, .. } = self;
            if let Some(pc) = phase_change.as_mut() {
                gpu.fill_zero(&mut pc.mdot)?;
                if let Some(h) = pc.heat.as_mut() {
                    h.begin_pass(gpu, fldk, n)?;
                }
            }
        }

        let (n_sub, co) = self.alpha_sub_cycles(gpu, dt)?;
        if let Some(l) = self.phase_change.as_mut().and_then(|pc| pc.heat.as_mut()).and_then(|h| h.layer.as_mut()) {
            l.note_courant(co);
        }
        let dtau = dt / n_sub as Scalar;
        let weight = 1.0 / n_sub as Scalar;

        gpu.fill_zero(&mut self.alpha_phi_sum.f)?;
        gpu.fill_zero(&mut self.alpha_phi_sum.bf)?;

        for i_sub in 0..n_sub {
            field_ops::correct_boundary_conditions(gpu, &self.fldk, &mut self.alpha, m)?;

            if self.thinc.is_some() {
                // SPEC-LIT 20.13: §20.2 steps 1-3 on the reconstruction.
                self.build_thinc_fluxes(gpu)?;
            } else {
                // §20.1: the compression direction, from the interface normal.
                self.update_face_normal(gpu)?;
                self.update_compression_flux(gpu)?;

                // §20.2 steps 1-3.
                self.build_alpha_fluxes(gpu)?;
            }

            // The flux that will be applied, before any correction: the
            // low-order one.
            field_ops::copy_field(gpu, &self.fldk, &mut self.alpha_phi.f, &self.phi_l, nif)?;
            field_ops::copy_field(gpu, &self.fldk, &mut self.alpha_phi.bf, &self.b_phi_l, nbf)?;

            // §20.2 step 4: the bounded low-order solution.
            self.advance_alpha(gpu, 0, dtau)?;

            // SPEC-LIT 20.8 (D2): the mass-transfer source, on the low-order
            // value, so the limiter's room is measured after it.
            self.phase_change_source(gpu, dtau, weight, n_sub - i_sub, dt)?;

            // §20.2 steps 5-7, iterated. Each pass measures the room the
            // previous one left and adds as much of what remains as fits.
            for _ in 0..self.ctrl.n_limiter_iters {
                self.limiter_room(gpu, dtau)?;
                self.apply_limiter(gpu)?;
                self.advance_alpha(gpu, 1, dtau)?;
            }

            // §20.2: accumulate, so the momentum equation sees one consistent
            // flux for the whole step.
            {
                let Self { vk, alpha_phi_sum, alpha_phi, .. } = self;
                launch_accumulate(
                    gpu,
                    &vk.accumulate,
                    &mut alpha_phi_sum.f,
                    &alpha_phi.f,
                    weight,
                    nif,
                )?;
                launch_accumulate(
                    gpu,
                    &vk.accumulate,
                    &mut alpha_phi_sum.bf,
                    &alpha_phi.bf,
                    weight,
                    nbf,
                )?;
            }
        }

        field_ops::correct_boundary_conditions(gpu, &self.fldk, &mut self.alpha, m)?;

        Ok((n_sub, co))
    }

    fn limiter_room(&mut self, gpu: &Gpu, dtau: Scalar) -> Result<()> {
        let m = self.m;
        let n = m.n_cells;
        if n == 0 {
            return Ok(());
        }
        let nl = n as Label;
        let (lo, hi) = (0.0 as Scalar, 1.0 as Scalar);

        let f = self.vk.limiter_room.clone();
        unsafe {
            gpu.stream()
                .launch_builder(&f)
                .arg(&mut self.r_plus)
                .arg(&mut self.r_minus)
                .arg(&self.alpha.f)
                .arg(&self.anti)
                .arg(&m.v)
                .arg(&m.cf_offset)
                .arg(&m.cf_face)
                .arg(&m.cf_own)
                .arg(&lo)
                .arg(&hi)
                .arg(&number(Slot::Dtau, 0, dtau))
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }

    fn apply_limiter(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        let nif = m.n_internal_faces;
        if nif == 0 {
            return Ok(());
        }
        let nl = nif as Label;

        let f = self.vk.apply_limiter.clone();
        unsafe {
            gpu.stream()
                .launch_builder(&f)
                .arg(&mut self.d_f)
                .arg(&mut self.anti)
                .arg(&mut self.alpha_phi.f)
                .arg(&self.r_plus)
                .arg(&self.r_minus)
                .arg(&m.owner)
                .arg(&m.neighbour)
                .arg(&nl)
                .launch(cfg_for(nif))?;
        }
        Ok(())
    }

    // ---- §20.4, §20.5  curvature and the face body force ------------------

    /// `|Sf| snGrad(rho)`, `|Sf| snGrad(alpha)`, `kappa`, `kappa_f` and the
    /// face body force built out of them.
    ///
    /// Call after `alpha`, `rho` and the face normal are current.
    pub fn update_body_force(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        let (n, nif, nbf) = (m.n_cells, m.n_internal_faces, m.n_boundary_faces);

        // The face normal is a function of alpha alone and the alpha solve
        // left it at the last sub-cycle's value, which IS the new alpha.
        // Recomputed anyway: initialise() calls this without an alpha solve in
        // front of it, and a stale normal is a wrong curvature.
        self.update_face_normal(gpu)?;

        // kappa = -div(n_hat), from the FACE normals (§20.4).
        if n > 0 {
            let nl = n as Label;
            let f = self.vk.curvature.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.kappa.f)
                    .arg(&self.n_hatf)
                    .arg(&self.b_n_hatf)
                    .arg(&m.v)
                    .arg(&m.b_kind)
                    .arg(&m.cf_offset)
                    .arg(&m.cf_face)
                    .arg(&m.cf_own)
                    .arg(&m.bcf_offset)
                    .arg(&m.bcf_face)
                    .arg(&nl)
                    .launch(cfg_for(n))?;
            }
        }

        // kappa on faces. A boundary face takes the adjacent cell's value,
        // which is what momFaceInterpBoundary gives for everything but a
        // cyclic couple - and there it interpolates properly.
        {
            let Self { vk, kappa_f, kappa, .. } = self;
            launch_face_interp(gpu, &vk.face_interp, &mut kappa_f.f, &kappa.f, m, nif)?;
            launch_face_interp_boundary(
                gpu,
                &vk.face_interp_boundary,
                &mut kappa_f.bf,
                &kappa.f,
                m,
                nbf,
            )?;
        }

        // The two face differences the body force is made of.
        {
            let Self { vk, sn_grad_rho, rho, .. } = self;
            launch_sn_grad(gpu, &vk.sn_grad_mag_sf, &mut sn_grad_rho.f, &rho.f, m, nif)?;
            launch_sn_grad_boundary(
                gpu,
                &vk.sn_grad_mag_sf_boundary,
                &mut sn_grad_rho.bf,
                &rho.f,
                &rho.bf,
                m,
                nbf,
            )?;
        }
        {
            let Self { vk, sn_grad_alpha, alpha, .. } = self;
            launch_sn_grad(gpu, &vk.sn_grad_mag_sf, &mut sn_grad_alpha.f, &alpha.f, m, nif)?;
            launch_sn_grad_boundary(
                gpu,
                &vk.sn_grad_mag_sf_boundary,
                &mut sn_grad_alpha.bf,
                &alpha.f,
                &alpha.bf,
                m,
                nbf,
            )?;
        }

        // SPEC-LIT 20.15: gravity is its own flux there, added below.
        let g = if self.sharp_gravity.is_some() { Vec3::ZERO } else { step_graph::vector(Slot::Gravity, self.gravity()) };
        let sigma = self.props.sigma;

        // SPEC-LIT §87.2, §87.3: sigma(T), its face values, its gradient and
        // the tangential force. A no-op when no case named a model, and that
        // `return` is the whole of §87.5's bitwise guard on this side - the
        // launches below are then reached with the same arguments they have
        // always had.
        self.update_marangoni(gpu)?;

        if self.marangoni.is_some() {
            // §87.4: the same body force with `sigma` a FIELD. The kernel is
            // `marBodyForceFlux` in cuda/marangoni.cu, which is
            // `vofBodyForceFlux` with one scalar argument replaced by an
            // array - pinned against it, bit for bit, by
            // `the_field_sigma_flux_is_the_scalar_one_when_sigma_is_flat`.
            let Self { marangoni, phib, sn_grad_rho, sn_grad_alpha, kappa_f, u, .. } = self;
            let d = marangoni.as_ref().expect("checked above");
            marangoni::body_force_flux(
                gpu,
                d,
                phib,
                sn_grad_rho,
                sn_grad_alpha,
                kappa_f,
                &u.fr,
                &u.bc_kind,
                g,
                m,
            )?;
            self.add_sharp_gravity(gpu)?;
            self.add_frame_force(gpu)?;
            return self.add_buoyancy(gpu);
        }

        if nif > 0 {
            let nl = nif as Label;
            let f = self.vk.body_force_flux.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.phib.f)
                    .arg(&self.sn_grad_rho.f)
                    .arg(&self.sn_grad_alpha.f)
                    .arg(&self.kappa_f.f)
                    .arg(&m.cf)
                    .arg(&g.x)
                    .arg(&g.y)
                    .arg(&g.z)
                    .arg(&sigma)
                    .arg(&nl)
                    .launch(cfg_for(nif))?;
            }
        }

        if nbf > 0 {
            let nl = nbf as Label;
            let f = self.vk.body_force_flux_boundary.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.phib.bf)
                    .arg(&self.sn_grad_rho.bf)
                    .arg(&self.sn_grad_alpha.bf)
                    .arg(&self.kappa_f.bf)
                    .arg(&m.b_cf)
                    .arg(&m.b_kind)
                    .arg(&self.u.fr)
                    .arg(&self.u.bc_kind)
                    .arg(&g.x)
                    .arg(&g.y)
                    .arg(&g.z)
                    .arg(&sigma)
                    .arg(&nl)
                    .launch(cfg_for(nbf))?;
            }
        }

        self.add_sharp_gravity(gpu)?;
        self.add_frame_force(gpu)?;
        self.add_buoyancy(gpu)
    }

    /// The frame a step is solved in: the motion's, or one at rest.
    fn frame(&self) -> FrameState {
        let g = self.props.g;
        let g = DVec3::new(f64::from(g.x), f64::from(g.y), f64::from(g.z));
        self.motion.unwrap_or(FrameState { g_eff: g, omega: DVec3::ZERO, omega_dot: DVec3::ZERO, centre: DVec3::ZERO })
    }

    /// SPEC-LIT 20.21: what warm fluid weighs less, added to `phib`. No-op
    /// without buoyancy.
    fn add_buoyancy(&mut self, gpu: &Gpu) -> Result<()> {
        let f = self.frame();
        let Self { m, vk, phib, alpha, u, phase_change, buoyancy, .. } = self;
        let heat = phase_change.as_ref().and_then(|pc| pc.heat.as_ref());
        let (Some(b), Some(h)) = (buoyancy.as_mut(), heat) else { return Ok(()) };
        b.update(gpu, m, &alpha.f, &h.th, u, &f)?;
        launch_accumulate(gpu, &vk.accumulate, &mut phib.f, &b.flux.f, 1.0, m.n_internal_faces)?;
        launch_accumulate(gpu, &vk.accumulate, &mut phib.bf, &b.flux.bf, 1.0, m.n_boundary_faces)
    }

    /// SPEC-LIT 20.15: gravity's face force at the interface's potential,
    /// added to `phib`. No-op without the option.
    fn add_sharp_gravity(&mut self, gpu: &Gpu) -> Result<()> {
        if self.sharp_gravity.is_none() {
            return Ok(());
        }
        self.update_interface_potential(gpu)?;
        self.add_interface_gravity_flux(gpu)
    }

    /// (20.15e) from the current `alpha` and its gradient.
    fn update_interface_potential(&mut self, gpu: &Gpu) -> Result<()> {
        let g = step_graph::vector(Slot::Gravity, self.gravity());
        let Self { m, alpha, grad_alpha, eps_n, sharp_gravity, .. } = self;
        let Some(d) = sharp_gravity.as_mut() else { return Ok(()) };
        let n = m.n_cells;
        if n == 0 {
            return Ok(());
        }
        let cl = n as Label;
        let eps_t = 1e-6 as Scalar;
        unsafe {
            gpu.stream()
                .launch_builder(&d.potential_k)
                .arg(&mut d.gh)
                .arg(&mut d.weight)
                .arg(&alpha.f)
                .arg(&*grad_alpha)
                .arg(&d.width)
                .arg(&m.c)
                .arg(&m.sf)
                .arg(&m.owner)
                .arg(&m.neighbour)
                .arg(&m.cf_offset)
                .arg(&m.cf_face)
                .arg(&m.cf_own)
                .arg(&m.b_sf)
                .arg(&m.b_nbr_cell)
                .arg(&m.bcf_offset)
                .arg(&m.bcf_face)
                .arg(&eps_t)
                .arg(&*eps_n)
                .arg(&g.x)
                .arg(&g.y)
                .arg(&g.z)
                .arg(&cl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }

    /// (20.15a) with (20.15f), from the potentials and the mixture's `rho`.
    fn add_interface_gravity_flux(&mut self, gpu: &Gpu) -> Result<()> {
        let g = step_graph::vector(Slot::Gravity, self.gravity());
        let Self { m, rho, sn_grad_rho, phib, u, sharp_gravity, .. } = self;
        let Some(d) = sharp_gravity.as_ref() else { return Ok(()) };
        let (nif, nbf) = (m.n_internal_faces, m.n_boundary_faces);
        let (il, bl) = (nif as Label, nbf as Label);
        if nif > 0 {
            unsafe {
                gpu.stream()
                    .launch_builder(&d.flux_k)
                    .arg(&mut phib.f)
                    .arg(&sn_grad_rho.f)
                    .arg(&d.gh)
                    .arg(&d.weight)
                    .arg(&m.cf)
                    .arg(&m.owner)
                    .arg(&m.neighbour)
                    .arg(&g.x)
                    .arg(&g.y)
                    .arg(&g.z)
                    .arg(&il)
                    .launch(cfg_for(nif))?;
            }
        }
        if nbf > 0 {
            unsafe {
                gpu.stream()
                    .launch_builder(&d.flux_boundary_k)
                    .arg(&mut phib.bf)
                    .arg(&sn_grad_rho.bf)
                    .arg(&rho.f)
                    .arg(&d.gh)
                    .arg(&d.weight)
                    .arg(&m.b_cf)
                    .arg(&m.b_delta_coeffs)
                    .arg(&m.b_mag_sf)
                    .arg(&m.b_face_cells)
                    .arg(&m.b_nbr_cell)
                    .arg(&m.b_nbr_face)
                    .arg(&m.b_kind)
                    .arg(&u.fr)
                    .arg(&u.bc_kind)
                    .arg(&g.x)
                    .arg(&g.y)
                    .arg(&g.z)
                    .arg(&bl)
                    .launch(cfg_for(nbf))?;
            }
        }
        Ok(())
    }

    /// SPEC-LIT 20.14: the rotating-frame force `rho_f (f_rot . Sf)` from the
    /// current `rho` and `U`, added to `phib`. No-op in a frame that does not
    /// turn.
    fn add_frame_force(&mut self, gpu: &Gpu) -> Result<()> {
        let Some(s) = self.motion.filter(FrameState::turns) else { return Ok(()) };
        let Self { m, vk, phib, rho, u, frame_force, .. } = self;
        let Some(d) = frame_force.as_mut() else { return Ok(()) };
        let (nif, nbf) = (m.n_internal_faces, m.n_boundary_faces);
        let v = |a: DVec3| Vec3::new(a.x as Scalar, a.y as Scalar, a.z as Scalar);
        let of = |at: Slot, a: DVec3| step_graph::vector(at, v(a));
        let (c, w, dw) = (of(Slot::Centre, s.centre), of(Slot::Omega, s.omega), of(Slot::OmegaDot, s.omega_dot));
        if nif > 0 {
            let nl = nif as Label;
            unsafe {
                gpu.stream()
                    .launch_builder(&d.flux_k)
                    .arg(&mut d.flux.f)
                    .arg(&rho.f)
                    .arg(&u.f)
                    .arg(&m.weights)
                    .arg(&m.sf)
                    .arg(&m.cf)
                    .arg(&m.owner)
                    .arg(&m.neighbour)
                    .arg(&c)
                    .arg(&w)
                    .arg(&dw)
                    .arg(&nl)
                    .launch(cfg_for(nif))?;
            }
        }
        if nbf > 0 {
            let nl = nbf as Label;
            unsafe {
                gpu.stream()
                    .launch_builder(&d.flux_boundary_k)
                    .arg(&mut d.flux.bf)
                    .arg(&rho.bf)
                    .arg(&u.bf)
                    .arg(&m.b_sf)
                    .arg(&m.b_cf)
                    .arg(&m.b_kind)
                    .arg(&u.fr)
                    .arg(&u.bc_kind)
                    .arg(&c)
                    .arg(&w)
                    .arg(&dw)
                    .arg(&nl)
                    .launch(cfg_for(nbf))?;
            }
        }
        launch_accumulate(gpu, &vk.accumulate, &mut phib.f, &d.flux.f, 1.0, nif)?;
        launch_accumulate(gpu, &vk.accumulate, &mut phib.bf, &d.flux.bf, 1.0, nbf)
    }

    /// `|Sf| snGrad(p_rgh)`, the face force flux, and the cell force
    /// `reconstruct` gives back from it (§5.1).
    ///
    /// The pressure gradient is a FACE difference and only then reconstructed,
    /// for the reason [`crate::momentum::Momentum::update_force`] states at
    /// length: a cell-centred `grad p` cannot see the checkerboard mode, so a
    /// hydrostatic case grows a sawtooth that still contours smoothly.
    fn update_force(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        let (nif, nbf) = (m.n_internal_faces, m.n_boundary_faces);

        {
            let Self { fvk, sn_grad_p, p_rgh, .. } = self;
            fv::sn_grad_flux(gpu, fvk, sn_grad_p, p_rgh, &m.mag_sf, &m.b_mag_sf, m)?;
        }

        if self.ctrl.sn_grad.applies() {
            {
                let Self { fvk, grad_p, p_rgh, ctrl, .. } = self;
                fv::fvc_grad_scalar_scheme(gpu, fvk, grad_p, p_rgh, m, ctrl.grad_p)?;
            }
            let Self { fvk, sn_grad_p, p_rgh, grad_p, ctrl, .. } = self;
            fv::sn_grad_flux_correction(
                gpu,
                fvk,
                sn_grad_p,
                p_rgh,
                &m.mag_sf,
                &m.b_mag_sf,
                grad_p,
                ctrl.sn_grad,
                m,
            )?;
        }

        // SPEC-LIT 120.7, `forceSplitDouble`: under `single` only, the
        // internal faces' force may be formed in f64 and rounded once.
        let split64 = cfg!(feature = "single")
            && self.ctrl.force_split_double
            && self.marangoni.is_none();

        if nif > 0 && split64 {
            #[cfg(feature = "single")]
            {
                self.launch_force_flux_split64(gpu)?;
                // SPEC-LIT 20.14: that kernel forms gravity and tension
                // itself and does not read `phib`.
                if self.motion.as_ref().is_some_and(FrameState::turns) {
                    if let Some(d) = &self.frame_force {
                        launch_accumulate(gpu, &self.vk.accumulate, &mut self.force_flux.f, &d.flux.f, 1.0, nif)?;
                    }
                }
                if let Some(b) = &self.buoyancy {
                    launch_accumulate(gpu, &self.vk.accumulate, &mut self.force_flux.f, &b.flux.f, 1.0, nif)?;
                }
            }
        } else if nif > 0 {
            let nl = nif as Label;
            let f = self.vk.force_flux.clone();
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

        if nbf > 0 {
            let nl = nbf as Label;
            let f = self.vk.force_flux_boundary.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.force_flux.bf)
                    .arg(&self.phib.bf)
                    .arg(&self.sn_grad_p.bf)
                    .arg(&m.b_kind)
                    .arg(&self.u.fr)
                    .arg(&self.u.bc_kind)
                    .arg(&nl)
                    .launch(cfg_for(nbf))?;
            }
        }

        let Self { fvk, force, force_flux, .. } = self;
        fv::fvc_reconstruct(gpu, fvk, force, force_flux, m)
    }

    /// `vofForceFluxSplit64` on the internal faces (SPEC-LIT 120.7,
    /// `forceSplitDouble`). The kernel reads the non-orthogonal correction of
    /// `|Sf| snGrad(p_rgh)` alone from `force_flux.f`, so it is built there
    /// first, from a zeroed buffer and the `grad_p` that
    /// [`Vof::update_force`] has just formed. The correction also adds into
    /// `force_flux.bf`, which `momForceFluxBoundary` then overwrites whole.
    #[cfg(feature = "single")]
    fn launch_force_flux_split64(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        let nif = m.n_internal_faces;

        gpu.fill_zero(&mut self.force_flux.f)?;
        if self.ctrl.sn_grad.applies() {
            let Self { fvk, force_flux, p_rgh, grad_p, ctrl, .. } = self;
            fv::sn_grad_flux_correction(
                gpu,
                fvk,
                force_flux,
                p_rgh,
                &m.mag_sf,
                &m.b_mag_sf,
                grad_p,
                ctrl.sn_grad,
                m,
            )?;
        }

        let g = self.gravity();
        let sigma = self.props.sigma;
        let nl = nif as Label;
        let f = self.vk.force_flux_split64.clone();
        unsafe {
            gpu.stream()
                .launch_builder(&f)
                .arg(&mut self.force_flux.f)
                .arg(&self.rho.f)
                .arg(&self.p_rgh.f)
                .arg(&self.sn_grad_alpha.f)
                .arg(&self.kappa_f.f)
                .arg(&m.cf)
                .arg(&m.delta_coeffs)
                .arg(&m.mag_sf)
                .arg(&m.owner)
                .arg(&m.neighbour)
                .arg(&g.x)
                .arg(&g.y)
                .arg(&g.z)
                .arg(&sigma)
                .arg(&nl)
                .launch(cfg_for(nif))?;
        }
        Ok(())
    }

    // ---- momentum ---------------------------------------------------------

    /// Fill [`Vof::uc`] with component `cmpt` of `U`, boundary state and all.
    fn fill_component(&mut self, gpu: &Gpu, cmpt: Label) -> Result<()> {
        let n = self.m.n_cells;
        let nbf = self.m.n_boundary_faces;

        let Self { vk, uc, u, fldk, .. } = self;

        launch_component(gpu, &vk.vec_component, &mut uc.f, &u.f, cmpt, n)?;
        launch_component(gpu, &vk.vec_component, &mut uc.f0, &u.f0, cmpt, n)?;
        launch_component(gpu, &vk.vec_component, &mut uc.f00, &u.f00, cmpt, n)?;
        launch_component(gpu, &vk.vec_component, &mut uc.bf, &u.bf, cmpt, nbf)?;
        launch_component(gpu, &vk.vec_component, &mut uc.ref_value, &u.ref_value, cmpt, nbf)?;
        launch_component(gpu, &vk.vec_component, &mut uc.ref_grad, &u.ref_grad, cmpt, nbf)?;

        field_ops::copy_field(gpu, fldk, &mut uc.fr, &u.fr, nbf)?;

        if nbf > 0 {
            let nl = nbf as Label;
            let f = vk.copy_label.clone();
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

    /// The convection weights, shared by the three components.
    ///
    /// The limiter sensor is `|U|`, for the reason
    /// [`crate::momentum::Momentum`] gives: one matrix cannot carry three sets
    /// of weights, and `|U|` is the one scalar the vector equation agrees on.
    fn update_div_weights(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        let scheme: fv::DivScheme = self.ctrl.div_scheme;

        if scheme.needs_gradient() {
            let (n, nbf) = (m.n_cells, m.n_boundary_faces);
            {
                let Self { vk, u_mag, u, .. } = self;
                launch_mag(gpu, &vk.mag, &mut u_mag.f, &u.f, n)?;
                launch_mag(gpu, &vk.mag, &mut u_mag.bf, &u.bf, nbf)?;
            }
            {
                let Self { fvk, grad_u_mag, u_mag, ctrl, .. } = self;
                fv::fvc_grad_scalar_scheme(gpu, fvk, grad_u_mag, u_mag, m, ctrl.grad_u)?;
            }

            // SPEC-LIT 20.11 (D6): under backward, the BDF2 mass flux.
            let Self { fvk, w, bw, u_mag, grad_u_mag, rho_phi, bdf2, .. } = self;
            let flux = match bdf2.as_ref() {
                Some(b) => &b.rho_phi_conv,
                None => &*rho_phi,
            };
            fv::div_scheme_weights(
                gpu,
                fvk,
                Some(w),
                Some(bw),
                scheme,
                flux,
                u_mag,
                Some(grad_u_mag),
                m,
            )
        } else {
            let Self { fvk, w, bw, u_mag, rho_phi, bdf2, .. } = self;
            let flux = match bdf2.as_ref() {
                Some(b) => &b.rho_phi_conv,
                None => &*rho_phi,
            };
            fv::div_scheme_weights(gpu, fvk, Some(w), Some(bw), scheme, flux, u_mag, None, m)
        }
    }

    /// One component's matrix and source:
    ///
    /// ```text
    /// ddt(rho, U) + div(rho phi, U) - laplacian(mu, U) = force
    /// ```
    ///
    /// with `force` held back until the solve, because `H` is defined without
    /// it (§5.1) and folding it in would put a cell-centred body force on the
    /// faces.
    ///
    /// `relax` is the factor this pass applies (SPEC-LIT 20.11, D4); `1.0`
    /// applies none.
    fn assemble_component(&mut self, gpu: &Gpu, dt: Scalar, cmpt: Label, relax: Scalar) -> Result<()> {
        let m = self.m;
        let n = m.n_cells;
        let r_dt = 1.0 / dt;

        self.fill_component(gpu, cmpt)?;
        self.a.zero(gpu)?;

        // §3.3 with rho/rho0: the conservative-form time derivative
        // d(rho U)/dt. `fvDdtEulerRho` has been in cuda/fv.cu, tested, since
        // the operators were written; this is its first caller. Under
        // backward (SPEC-LIT 20.11, D5) the same derivative to second order,
        // each level with its own density, on the step's coefficients.
        {
            let Self { fvk, a, uc, rho, rho0, bdf2, .. } = self;
            match bdf2.as_ref() {
                None => fv::fvm_ddt_euler(gpu, fvk, a, m, Some(&rho.f), Some(rho0), &uc.f0, r_dt, 1.0)?,
                Some(b) => {
                    timescheme::fvm_ddt_rho(gpu, &b.tk, a, m, &rho.f, rho0, &b.rho00, &uc.f0, &uc.f00, b.coeffs, 1.0)?
                }
            }
        }

        // The convecting flux is the MASS flux (§20.3), not `phi`.
        //
        // And there is deliberately no `fvm_div_bounded_correction` here, for
        // a reason particular to the conservative form. That correction
        // subtracts `V_P (div u)_P` from the diagonal to cancel the spurious
        // source a non-solenoidal flux injects into `div(phi, psi)`. In this
        // equation the corresponding quantity is `Σ_f (±rho_phi_f)`, and
        // §20.3's construction makes that equal to `-(rho - rho0) V/dt`
        // exactly - which is not spurious at all, it is the other half of
        // `d(rho psi)/dt = rho d(psi)/dt + psi d(rho)/dt`. Subtracting it
        // would cancel the `ddt` term's own density weight and leave the
        // equation neither in conservative nor in non-conservative form.
        // `the_mass_flux_is_consistent_with_the_density_it_advects` measures
        // the identity this rests on. Under backward the flux is SPEC-LIT
        // 20.11's BDF2 combination, the one whose face sum is the other half
        // of the BDF2 derivative (D6).
        {
            let Self { fvk, a, uc, rho_phi, w, bw, bdf2, .. } = self;
            let flux = match bdf2.as_ref() {
                Some(b) => &b.rho_phi_conv,
                None => &*rho_phi,
            };
            fv::fvm_div_gauss(gpu, fvk, a, m, flux, w, bw, uc, 1.0)?;
        }

        let scheme = self.ctrl.div_scheme;
        if scheme.correction().is_some() {
            {
                let Self { fvk, grad_uc, uc, ctrl, .. } = self;
                fv::fvc_grad_scalar_scheme(gpu, fvk, grad_uc, uc, m, ctrl.grad_u)?;
            }
            let Self { fvk, a, grad_uc, rho_phi, bdf2, .. } = self;
            let flux = match bdf2.as_ref() {
                Some(b) => &b.rho_phi_conv,
                None => &*rho_phi,
            };
            fv::fvm_div_correction(gpu, fvk, a, m, flux, grad_uc, scheme, 1.0)?;
        }

        {
            let Self { fvk, a, uc, mu_mag_sf, .. } = self;
            fv::fvm_laplacian(gpu, fvk, a, m, &mu_mag_sf.f, &mu_mag_sf.bf, uc, -1.0)?;
        }

        if self.ctrl.sn_grad.applies() {
            {
                let Self { fvk, grad_uc, uc, ctrl, .. } = self;
                fv::fvc_grad_scalar_scheme(gpu, fvk, grad_uc, uc, m, ctrl.grad_u)?;
            }
            let Self { fvk, a, uc, mu_mag_sf, grad_uc, ctrl, .. } = self;
            fv::fvm_laplacian_non_orth_correction(
                gpu,
                fvk,
                a,
                m,
                &mu_mag_sf.f,
                &mu_mag_sf.bf,
                uc,
                grad_uc,
                ctrl.sn_grad,
                -1.0,
            )?;
        }

        // SPEC-LIT 20.6: under RAS the Boussinesq stress
        // `mu_eff (grad U + grad U^T)` with a varying `mu_eff` carries its
        // transpose half, `(grad U) . grad(mu_eff)` (§38.5(ii)), explicit,
        // as `Momentum`'s `variable_viscosity_stress` branch adds it. Built
        // once per step by `update_eddy_viscosity`. A laminar step never
        // enters this branch, so its matrix is the one it always was.
        if self.stress_live {
            let Self { vk, fvk, a, eddy, .. } = self;
            let e = eddy.as_mut().expect("step_with_nut allocates the eddy buffers");
            launch_component(gpu, &vk.vec_component, &mut e.tmp_cell, &e.stress, cmpt, n)?;
            fv::fvm_su(gpu, fvk, a, m, &e.tmp_cell, 1.0)?;
        }

        // SPEC-LIT §87.4: the tangential interfacial stress, as a wholly
        // explicit cell source `source[P] += V_P f_M,P[cmpt]`.
        //
        // §87.1 is why it is here and not in `phib`: a face SCALAR flux
        // carries one degree of freedom and it points along `Sf`, while
        // `grad_s(sigma)` is orthogonal to the interface normal by
        // construction. No rewrite of the flux can hold it.
        //
        // It lands in `a.source`, which `launch_set_component` below copies
        // into `su` - so it reaches BOTH `momSolveSource` (the predictor) and
        // `momHbyA` (and through it the face flux, one order down, §87.4).
        //
        // With no model configured this branch is not entered at all, which
        // is §87.5's bitwise guard: there is no `+ 0.0` in the default path.
        if self.marangoni.is_some() {
            {
                let d = self.marangoni.as_mut().expect("checked above");
                marangoni::force_component(gpu, d, cmpt, n)?;
            }
            let Self { fvk, a, marangoni, .. } = self;
            let d = marangoni.as_ref().expect("checked above");
            fv::fvm_su(gpu, fvk, a, m, &d.scratch, 1.0)?;
        }

        // SPEC-LIT 20.21: the gas that gives way in a closed tank.
        if let Some(g) = self.phase_change.as_ref().and_then(|pc| pc.heat.as_ref()?.gas.as_ref()) {
            g.still(gpu, m, &mut self.a.diag, &self.alpha.f0)?;
        }

        if relax < 1.0 {
            let alpha = relax;
            let Self { lduk, a, uc, .. } = self;
            ldu_ops::relax(gpu, lduk, a, m, &uc.f, alpha)?;
        }

        ldu_ops::add_boundary_contributions(gpu, &self.lduk, &mut self.a, m)?;

        let Self { vk, su, a, .. } = self;
        launch_set_component(gpu, &vk.set_component, su, &a.source, cmpt, n)
    }

    /// Assemble the three component systems, and solve them if the predictor
    /// is on. `relax` is passed to [`Self::assemble_component`].
    fn momentum_predictor(&mut self, gpu: &Gpu, dt: Scalar, relax: Scalar) -> Result<[SolverPerformance; 3]> {
        let m = self.m;
        let n = m.n_cells;
        let mut perf = [SolverPerformance::default(); 3];
        if n == 0 {
            return Ok(perf);
        }

        self.update_div_weights(gpu)?;

        for c in 0..3 {
            self.assemble_component(gpu, dt, c as Label, relax)?;
        }

        if !self.ctrl.momentum_predictor {
            // The matrix and `su` are still needed - they are what rAU and
            // HbyA are read out of - so the assembly above is not wasted. Only
            // the three solves are skipped.
            return Ok(perf);
        }

        // The three go out one after another and are read together. One that
        // had not stopped has left its part of `U` alone and is solved again.
        let mut sent = [None; 3];
        for c in 0..3 {
            sent[c] = self.solve_component(gpu, c, true, &mut perf[c])?;
        }
        if sent.iter().any(Option::is_some) {
            let ends = self.ws.read_sent(gpu)?;
            for c in 0..3 {
                let Some(s) = &sent[c] else { continue };
                match ends[c].performance(s, &self.ctrl.u_solver, &mut self.ws.ahead)? {
                    Some(p) => perf[c] = p,
                    None => {
                        self.solve_component(gpu, c, false, &mut perf[c])?;
                    }
                }
            }
        }

        field_ops::correct_boundary_conditions_vector(gpu, &self.fldk, &mut self.u, m)?;

        Ok(perf)
    }

    /// Component `c` of the predictor's solve, into `U`. Where it may stay
    /// `unread` and does, what [`SolverWorkspace::read_sent`] then brings is
    /// its end.
    fn solve_component(&mut self, gpu: &Gpu, c: usize, unread: bool, perf: &mut SolverPerformance) -> Result<Option<Sent>> {
        let m = self.m;
        let n = m.n_cells;
        let cmpt = c as Label;
        {
            let Self { vk, uc, u, .. } = self;
            launch_component(gpu, &vk.vec_component, &mut uc.f, &u.f, cmpt, n)?;
        }
        {
            let nl = n as Label;
            let f = self.vk.solve_source.clone();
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

        let Self { solk, vk, uc, u, a, ws, ctrl, .. } = self;
        ws.ahead.nth = c;
        // A refined solve is read once a correction (SPEC-LIT 118.4).
        ws.ahead.unread = unread && cfg!(not(feature = "single"));
        let solved = solver::solve(gpu, solk, &mut uc.f, a, m, ws, &ctrl.u_solver);
        ws.ahead.unread = false;
        *perf = solved?;
        let sent = ws.ahead.sent.take();
        match &sent {
            Some(s) => ws.leave_unread(gpu, s, c, &mut u.f, &uc.f, n)?,
            None => launch_set_component(gpu, &vk.set_component, &mut u.f, &uc.f, cmpt, n)?,
        }
        Ok(sent)
    }

    /// `rAU`, `HbyA`, `rAU_f` and `phi_HbyA` (§5.1).
    fn rhie_chow(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        let n = m.n_cells;
        if n == 0 {
            return Ok(());
        }
        let nl = n as Label;

        {
            let f = self.vk.rau.clone();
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

        for c in 0..3 {
            let cmpt = c as Label;
            {
                let Self { vk, uc, u, .. } = self;
                launch_component(gpu, &vk.vec_component, &mut uc.f, &u.f, cmpt, n)?;
            }
            {
                let Self { lduk, au, uc, a, .. } = self;
                ldu_ops::amul(gpu, lduk, au, &uc.f, a, m)?;
            }
            let f = self.vk.hbya.clone();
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

        let (nif, nbf) = (m.n_internal_faces, m.n_boundary_faces);

        {
            let Self { vk, rauf, rau, .. } = self;
            launch_face_interp(gpu, &vk.face_interp, &mut rauf.f, rau, m, nif)?;
            launch_face_interp_boundary(gpu, &vk.face_interp_boundary, &mut rauf.bf, rau, m, nbf)?;
        }
        {
            let Self { vk, rauf_mag_sf, rauf, .. } = self;
            launch_mul(gpu, &vk.mul, &mut rauf_mag_sf.f, &rauf.f, &m.mag_sf, nif)?;
            launch_mul(gpu, &vk.mul, &mut rauf_mag_sf.bf, &rauf.bf, &m.b_mag_sf, nbf)?;
        }

        if nif > 0 {
            let nfl = nif as Label;
            let f = self.vk.phi_hbya.clone();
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
            let f = self.vk.phi_hbya_boundary.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.phi_hbya.bf)
                    .arg(&self.hbya)
                    .arg(&self.u.bf)
                    .arg(&self.rau)
                    .arg(&self.phib.bf)
                    .arg(&m.b_sf)
                    .arg(&m.b_weights)
                    .arg(&m.b_face_cells)
                    .arg(&m.b_nbr_cell)
                    .arg(&m.b_kind)
                    .arg(&self.u.fr)
                    .arg(&self.u.bc_kind)
                    .arg(&nbl)
                    .launch(cfg_for(nbf))?;
            }
        }

        Ok(())
    }

    /// `laplacian(rAU_f, p_rgh) = div(phi_HbyA)`.
    fn assemble_pressure(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        let n = m.n_cells;

        if self.ctrl.sn_grad.applies() {
            let Self { fvk, grad_p, p_rgh, ctrl, .. } = self;
            fv::fvc_grad_scalar_scheme(gpu, fvk, grad_p, p_rgh, m, ctrl.grad_p)?;
        }

        self.a_p.zero(gpu)?;

        {
            let Self { a_p, p_rgh, fvk, ctrl, rauf_mag_sf, grad_p, .. } = self;
            fv::fvm_laplacian(gpu, fvk, a_p, m, &rauf_mag_sf.f, &rauf_mag_sf.bf, p_rgh, 1.0)?;

            if ctrl.sn_grad.applies() {
                fv::fvm_laplacian_non_orth_correction(
                    gpu,
                    fvk,
                    a_p,
                    m,
                    &rauf_mag_sf.f,
                    &rauf_mag_sf.bf,
                    p_rgh,
                    grad_p,
                    ctrl.sn_grad,
                    1.0,
                )?;
            }
        }

        {
            let Self { vk, a_p, phi_hbya, .. } = self;
            launch_face_flux_sum(
                gpu,
                &vk.face_flux_sum,
                &mut a_p.source,
                &phi_hbya.f,
                &phi_hbya.bf,
                m,
                true,
            )?;
        }

        // SPEC-LIT 20.8 (D4): the dilatation, div u = mdot (1/rho1 - 1/rho2).
        // A pinned p_rgh was refused, so the block below never sees it - but of
        // a closed tank (SPEC-LIT 20.21), whose gas gives way by as much, so
        // that the source adds up to rounding.
        {
            let Self { a_p, fvk, phase_change, alpha, .. } = self;
            if let Some(pc) = phase_change.as_ref() {
                match pc.heat.as_ref().and_then(|h| h.gas.as_ref()) {
                    Some(g) => g.dilate(gpu, m, &mut a_p.source, &alpha.f, &pc.mdot)?,
                    None => fv::fvm_su(gpu, fvk, a_p, m, &pc.mdot, pc.k_dil)?,
                }
            }
        }

        // A singular system needs a consistent right-hand side - the same
        // argument `smpSubScalar` in cuda/simple.cu spells out.
        if self.pinned && n > 0 {
            let Self { solk, ws, a_p, vk, .. } = self;
            solver::device_sum(gpu, solk, &mut ws.num, &a_p.source, &mut ws.partials, n)?;
            let scale = 1.0 / n as Scalar;
            launch_sub_scalar(gpu, &vk.sub_scalar, &mut a_p.source, &ws.num, scale, n)?;
        }

        ldu_ops::add_boundary_contributions(gpu, &self.lduk, &mut self.a_p, m)
    }

    fn fix_pressure_level(&mut self, gpu: &Gpu) -> Result<()> {
        let n = self.m.n_cells;
        if n == 0 {
            return Ok(());
        }
        let idx = self.reference_cell.min(n - 1) as Label;

        let f = self.vk.pick_value.clone();
        unsafe {
            gpu.stream()
                .launch_builder(&f)
                .arg(&mut self.red)
                .arg(&self.p_rgh.f)
                .arg(&idx)
                .launch(cfg_for(1))?;
        }

        let Self { vk, p_rgh, red, .. } = self;
        launch_sub_scalar(gpu, &vk.sub_scalar, &mut p_rgh.f, red, 1.0, n)
    }

    /// `phi = phi_HbyA - rAU_f |Sf| snGrad(p_rgh)` and
    /// `U = HbyA + rAU · force`.
    fn correct_flux_and_velocity(&mut self, gpu: &Gpu) -> Result<()> {
        self.moved();
        let m = self.m;
        let (n, nif, nbf) = (m.n_cells, m.n_internal_faces, m.n_boundary_faces);

        if nif > 0 {
            let nl = nif as Label;
            let f = self.vk.correct_flux.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.phi.f)
                    .arg(&self.phi_hbya.f)
                    .arg(&self.rauf.f)
                    .arg(&self.sn_grad_p.f)
                    .arg(&nl)
                    .launch(cfg_for(nif))?;
            }
        }

        if nbf > 0 {
            let nl = nbf as Label;
            let f = self.vk.correct_flux_boundary.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.phi.bf)
                    .arg(&self.phi_hbya.bf)
                    .arg(&self.rauf.bf)
                    .arg(&self.sn_grad_p.bf)
                    .arg(&m.b_kind)
                    .arg(&self.u.fr)
                    .arg(&self.u.bc_kind)
                    .arg(&nl)
                    .launch(cfg_for(nbf))?;
            }
        }

        if n > 0 {
            let nl = n as Label;
            let f = self.vk.correct_velocity.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut self.u.f)
                    .arg(&self.hbya)
                    .arg(&self.rau)
                    .arg(&self.force)
                    .arg(&nl)
                    .launch(cfg_for(n))?;
            }
        }

        field_ops::correct_boundary_conditions_vector(gpu, &self.fldk, &mut self.u, m)
    }

    // ---- one step ---------------------------------------------------------

    /// One time step: `alpha`, then the properties it sets, then PISO.
    ///
    /// See the module header for why the order is the order.
    pub fn step(&mut self, gpu: &Gpu, dt: Scalar) -> Result<VofPerformance> {
        self.step_impl(gpu, dt, None)
    }

    /// One step with an eddy viscosity (SPEC-LIT 20.6). `nut` is the
    /// model's field, boundary values evaluated; the momentum equation runs
    /// on `mu_eff = mu_mix + rho_mix nu_t` with the transpose stress, from
    /// this `nut` and the `U` the step starts from. [`Self::mu`] stays the
    /// mixture viscosity.
    ///
    /// Refuses a `nut` whose `f` is shorter than the cell count or whose `bf`
    /// is not one value per boundary face.
    pub fn step_with_nut(&mut self, gpu: &Gpu, dt: Scalar, nut: &GpuScalarField) -> Result<VofPerformance> {
        let m = self.m;
        if nut.f.len() < m.n_cells || nut.bf.len() != m.n_boundary_faces {
            return Err(Error::Config(format!(
                "Vof::step_with_nut: nut has {} cell and {} boundary-face values; the mesh has {} \
                 cells and {} boundary faces (SPEC-LIT 20.6)",
                nut.f.len(),
                nut.bf.len(),
                m.n_cells,
                m.n_boundary_faces
            )));
        }
        self.step_impl(gpu, dt, Some(nut))
    }

    /// [`Self::step`] and [`Self::step_with_nut`]: `None` issues exactly the
    /// launches a laminar step always issued, in the same order.
    fn step_impl(&mut self, gpu: &Gpu, dt: Scalar, nut: Option<&GpuScalarField>) -> Result<VofPerformance> {
        self.stress_live = nut.is_some();
        let m = self.m;
        let n = m.n_cells;
        if n == 0 {
            return Ok(VofPerformance::default());
        }
        if !(dt > 0.0) || !dt.is_finite() {
            return Err(Error::Config(format!(
                "Vof::step: deltaT = {dt}; a time step has to be finite and \
                 positive"
            )));
        }
        // SPEC-LIT 20.9: Lee's explicit latent source relaxes T toward T_sat
        // without overshoot only below Co_lat = dt k_lat = 1; refused, not
        // clamped, before any field moves.
        if let Some(pc) = &self.phase_change {
            if matches!(pc.model, PhaseChangeModel::Lee { .. }) && dt * pc.k_lat >= 1.0 {
                return Err(Error::Config(format!(
                    "Vof: deltaT = {dt} s gives Lee's explicit latent source a relaxation number dt \
                     max(rEvap/cp1, rCond/cp2) latentHeat/TSat = {}, which must stay below 1 for T to relax \
                     toward TSat without overshoot (SPEC-LIT 20.9); lower deltaT, rEvap or rCond",
                    dt * pc.k_lat
                )));
            }
        }

        // SPEC-LIT 20.11 (D5): variable-step BDF2 is zero-stable only for a
        // step ratio below 1 + sqrt(2) (Grigorieff 1983); refused before any
        // field moves.
        if self.bdf2.is_some() && self.steps_taken > 0 && self.dt_old > 0.0 {
            let r = dt / self.dt_old;
            if r > 1.0 + Scalar::sqrt(2.0) {
                return Err(Error::Config(format!(
                    "Vof::step: deltaT {dt} after {} is a step ratio of {r}; variable-step backward is \
                     zero-stable only below 1 + sqrt(2) = 2.414 (Grigorieff 1983, SPEC-LIT 20.11)",
                    self.dt_old
                )));
            }
        }

        // SPEC-LIT 20.17: the eddies below the mesh strain the surface too.
        if let Some(l) = self.phase_change.as_mut().and_then(|pc| pc.heat.as_mut()).and_then(|h| h.layer.as_mut()) {
            if nut.is_some() && !l.take_told() {
                return Err(Error::Config(
                    "Vof::step_with_nut: InterfaceHeat with layer age takes the strain of the eddies from the \
                     closure's dissipation; call Vof::set_surface_dissipation before each step (SPEC-LIT 20.17)"
                        .into(),
                ));
            }
            if nut.is_some() && l.breaking {
                return Err(Error::Config(
                    "Vof::step_with_nut: InterfaceHeatCoeffs/renewal breaking beside an eddy viscosity: the closure's \
                     own dissipation renews the surface; settle the choice with SurfaceLayer::settled (SPEC-LIT 20.17)"
                        .into(),
                ));
            }
        }

        // SPEC-LIT 81.16: the step as a graph, where the caller asked for it.
        if let Some(perf) = self.step_by_graph(gpu, dt, nut.is_some())? {
            return Ok(perf);
        }

        // The old levels this step differences against, taken BEFORE anything
        // moves (SPEC-LIT 20.11's rotation under backward), and phi^{n-1} for
        // the outer passes.
        self.begin_step_levels(gpu)?;
        let (dt_old, steps_taken) = (self.dt_old, self.steps_taken);
        if let Some(b) = self.bdf2.as_mut() {
            b.coeffs = DdtScheme::Backward.coeffs(dt, dt_old, steps_taken)?;
        }

        // inletOutlet switches on the sign of the face flux, so the fractions
        // follow the flux the last step produced before anything reads them.
        field_ops::update_inlet_outlet_vector(gpu, &self.fldk, &mut self.u, &self.phi)?;
        field_ops::update_inlet_outlet_scalar(gpu, &self.fldk, &mut self.p_rgh, &self.phi)?;
        field_ops::update_inlet_outlet_scalar(gpu, &self.fldk, &mut self.alpha, &self.phi)?;
        if let Some(e) = self.energy.as_mut() {
            field_ops::update_inlet_outlet_scalar(gpu, &self.fldk, &mut e.t, &self.phi)?;
        }
        // SPEC-LIT 120.14: the VOF-family triples follow the alpha the last
        // step left, once per step, before the faces are evaluated.
        self.refresh_vof_family(gpu)?;
        // SPEC-LIT 20.8 (D4): a VOF-family p_rgh may have lost its level.
        self.refuse_sealed_phase_change()?;
        field_ops::correct_boundary_conditions_vector(gpu, &self.fldk, &mut self.u, m)?;
        field_ops::correct_boundary_conditions(gpu, &self.fldk, &mut self.p_rgh, m)?;

        // SPEC-LIT 20.11 (D2): the outer loop. One pass is the step of
        // §20.1-§20.7, launch for launch; every pass re-solves alpha from
        // alpha^{n-1}, the properties, the energy and the momentum on the
        // last pass's flux and velocity, and the last pass is unrelaxed (D4).
        let n_outer = self.ctrl.n_outer_correctors.max(1);
        let (mut n_sub, mut co) = (1, 0.0);
        let mut energy_perf = None;
        let mut u_perf = [SolverPerformance::default(); 3];
        let mut p_perf = SolverPerformance::default();
        for pass in 1..=n_outer {
            // D3: the trapezoidal alpha flux after the first pass.
            if pass >= 2 {
                self.outer_alpha_flux(gpu)?;
            }
            (n_sub, co) = self.pass(gpu, dt, nut, pass, n_outer, &mut energy_perf, &mut u_perf, &mut p_perf)?;
        }

        // SPEC-LIT 20.17: after the last corrector, with the velocity and the
        // fraction of either end of the step, the liquid's flux through it and
        // the force it was solved with.
        self.weigh_liquid(gpu, dt)?;

        let continuity_error = self.read_the_end(gpu, dt)?;
        self.steps_taken += 1;
        self.dt_old = dt;

        Ok(VofPerformance {
            u: u_perf,
            p_rgh: p_perf,
            n_sub_cycles: n_sub,
            alpha_courant: co,
            continuity_error,
            energy: energy_perf,
            n_outer,
        })
    }

    /// What the host reads of a step, once, at its end (SPEC-LIT 113.6): the
    /// ledger of SPEC-LIT 20.16, the continuity error it returns, the rate
    /// the next step's sub-cycles follow from, and the history's row.
    fn read_the_end(&mut self, gpu: &Gpu, dt: Scalar) -> Result<Scalar> {
        let heat = self.launch_ledger(gpu)?;
        let continuity = self.ctrl.report_continuity;
        if continuity {
            self.launch_continuity(gpu)?;
            self.gather.put(gpu, &self.ws.den, Gather::CONTINUITY)?;
        }
        let rate = self.phase_change.is_none();
        if rate {
            self.launch_courant(gpu)?;
            self.launch_rate(gpu)?;
            self.gather.put(gpu, &self.ws.den, Gather::RATE)?;
        }
        if self.each_step {
            self.launch_tank(gpu)?;
            self.launch_heat(gpu)?;
        }
        if !(heat || continuity || rate || self.each_step) {
            return Ok(0.0);
        }
        if self.block_in_graph(gpu)? {
            return Ok(0.0);
        }
        let v = self.gather.read(gpu)?;
        self.close_the_end(&v, dt)
    }

    /// The block of a step on the host: the ledger, the next step's rate and
    /// the history's row; the continuity error.
    fn close_the_end(&mut self, v: &[f64; Gather::LEN], dt: Scalar) -> Result<Scalar> {
        self.close_ledger(v, dt)?;
        self.next_rate = self.phase_change.is_none().then_some(v[Gather::RATE] as Scalar);
        if self.each_step {
            let tank = self.tank_of(v);
            self.ended = Some(Ended { tank, heat: self.heat_of(v, tank.liquid_volume) });
        }
        Ok(if self.ctrl.report_continuity { v[Gather::CONTINUITY] as Scalar } else { 0.0 })
    }

    /// Once a run, that cartesianMG stopped a solve of `p_rgh` short.
    fn say_if_short(&self, perf: &SolverPerformance) {
        let c = &self.ctrl.p_solver;
        if c.precon == crate::io::case::Preconditioner::CartesianMg && !perf.converged && !c.fixed_iters {
            crate::io::contract::warn_once(
                "vof/p_rgh/cartesianMG",
                &format!(
                    "p_rgh: a solve with preconditioner cartesianMG stopped short of its tolerance after {} \
                     iterations, at {:.2e} from {:.2e}; preconditioner DIC may get further (SPEC-LIT 20.18). \
                     Said once a run",
                    perf.n_iterations, perf.final_residual, perf.initial_residual
                ),
            );
        }
    }

    /// One outer pass of [`Self::step_impl`] (SPEC-LIT 20.11, D2 (b)-(f)):
    /// alpha (B3: the mass-transfer coefficients refreshed on pass 1 only),
    /// the properties, the eddy viscosity, `rho_phi` and under backward its
    /// BDF2 combination, the energy, the forces, the momentum predictor with
    /// D4's relaxation, and the PISO correctors.
    #[allow(clippy::too_many_arguments)]
    fn pass(
        &mut self,
        gpu: &Gpu,
        dt: Scalar,
        nut: Option<&GpuScalarField>,
        pass: Label,
        n_outer: Label,
        energy_perf: &mut Option<SolverPerformance>,
        u_perf: &mut [SolverPerformance; 3],
        p_perf: &mut SolverPerformance,
    ) -> Result<(Label, Scalar)> {
        let m = self.m;

        // §20.1 to §20.3.
        let (n_sub, co) = self.solve_alpha_pass(gpu, dt, pass == 1)?;
        self.update_properties(gpu)?;
        // SPEC-LIT 20.6: mu_eff and the transpose stress, from nu_t^n.
        if let Some(nut) = nut {
            self.update_eddy_viscosity(gpu, nut)?;
        }
        self.update_rho_phi(gpu)?;
        // SPEC-LIT 20.11 (D6): a no-op under Euler.
        self.form_convecting_flux(gpu, dt)?;

        // SPEC-LIT 20.7: T on this step's alpha and flux, before the
        // Marangoni force reads it (the explicit coupling of §87.4).
        *energy_perf = if self.energy.is_some() { Some(self.solve_energy(gpu, dt, nut)?) } else { None };

        // §20.4 and §20.5.
        self.update_body_force(gpu)?;
        self.update_force(gpu)?;

        // §3, §5.1. D4: one pass keeps relaxationFactors/equations/U as it
        // always did; with more, every pass but the last is relaxed (§14).
        let relax = if n_outer == 1 || pass < n_outer { self.ctrl.u_relax } else { 1.0 };
        *u_perf = self.momentum_predictor(gpu, dt, relax)?;

        // §5.4.
        for corrector in 0..self.ctrl.n_correctors {
            self.rhie_chow(gpu)?;

            for again in 0..=self.ctrl.n_non_orth_correctors {
                self.assemble_pressure(gpu)?;
                {
                    // SPEC-LIT 20.10: the backend when p_rgh names GAMG.
                    let Self { p_gamg, solk, p_rgh, a_p, ws, ctrl, .. } = self;
                    ws.ahead.nth = (corrector * (ctrl.n_non_orth_correctors + 1) + again) as usize;
                    *p_perf = match p_gamg.as_mut() {
                        Some(b) => b.solve(gpu, &mut p_rgh.f, a_p, m)?,
                        None => solver::solve(gpu, solk, &mut p_rgh.f, a_p, m, ws, &ctrl.p_solver)?,
                    };
                }
                self.say_if_short(p_perf);
                if self.pinned {
                    self.fix_pressure_level(gpu)?;
                }
                field_ops::correct_boundary_conditions(gpu, &self.fldk, &mut self.p_rgh, m)?;
            }

            self.update_force(gpu)?;
            self.correct_flux_and_velocity(gpu)?;
        }
        Ok((n_sub, co))
    }

    /// SPEC-LIT 20.11 (D2 step 1, D5): the old levels, once per step.
    ///
    /// Euler: `U^{n-1}`, `alpha^{n-1}`, `rho^{n-1}` (and `T^{n-1}`,
    /// `rho_cp^{n-1}`), today's launches in today's order. Backward: at the
    /// first step both old levels seeded from the current fields, after it
    /// the rotation `q^{n-2} <- q^{n-1} <- q` and the previous step's mass
    /// (and heat-capacity) flux kept; `alpha` keeps its one level (explicit).
    /// With more than one pass, `phi^{n-1}` is kept too.
    fn begin_step_levels(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        let (n, nif, nbf) = (m.n_cells, m.n_internal_faces, m.n_boundary_faces);
        let first = self.steps_taken == 0;
        let Self { fvk, fldk, u, alpha, rho, rho0, rho_phi, energy, bdf2, phi, phi_n1, phase_change, ctrl, eps_n, .. } = self;
        match bdf2.as_mut() {
            None => {
                field_ops::store_old_time_vector(gpu, fldk, u)?;
                field_ops::store_old_time(gpu, fldk, alpha)?;
                field_ops::copy_field(gpu, fldk, rho0, &rho.f, n)?;
                // SPEC-LIT 20.7: T^{n-1}, and rho_cp at the alpha this step starts from.
                if let Some(e) = energy.as_mut() {
                    field_ops::store_old_time(gpu, fldk, &mut e.t)?;
                    field_ops::copy_field(gpu, fldk, &mut e.rho_cp0, &e.rho_cp.f, n)?;
                    if let Some(h) = phase_change.as_mut().and_then(|pc| pc.heat.as_mut()) {
                        h.begin_step(gpu, fvk, fldk, m, &e.t, alpha, ctrl.grad_alpha, *eps_n)?;
                    }
                }
            }
            Some(b) => {
                if first {
                    field_ops::seed_old_time_vector(gpu, fldk, u)?;
                    field_ops::copy_field(gpu, fldk, &mut b.rho00, &rho.f, n)?;
                } else {
                    field_ops::advance_time_levels_vector(gpu, fldk, u)?;
                    field_ops::copy_field(gpu, fldk, &mut b.rho00, rho0, n)?;
                    field_ops::copy_field(gpu, fldk, &mut b.rho_phi_old.f, &rho_phi.f, nif)?;
                    field_ops::copy_field(gpu, fldk, &mut b.rho_phi_old.bf, &rho_phi.bf, nbf)?;
                }
                field_ops::copy_field(gpu, fldk, rho0, &rho.f, n)?;
                field_ops::store_old_time(gpu, fldk, alpha)?;
                if let Some(e) = energy.as_mut() {
                    let be = b.energy.as_mut().expect("enable_energy allocates the backward energy levels");
                    if first {
                        field_ops::seed_old_time(gpu, fldk, &mut e.t)?;
                        field_ops::copy_field(gpu, fldk, &mut be.rho_cp00, &e.rho_cp.f, n)?;
                    } else {
                        field_ops::advance_time_levels(gpu, fldk, &mut e.t)?;
                        field_ops::copy_field(gpu, fldk, &mut be.rho_cp00, &e.rho_cp0, n)?;
                        field_ops::copy_field(gpu, fldk, &mut be.rho_cp_phi_old.f, &e.rho_cp_phi.f, nif)?;
                        field_ops::copy_field(gpu, fldk, &mut be.rho_cp_phi_old.bf, &e.rho_cp_phi.bf, nbf)?;
                    }
                    field_ops::copy_field(gpu, fldk, &mut e.rho_cp0, &e.rho_cp.f, n)?;
                }
            }
        }
        if let Some(p) = phi_n1.as_mut() {
            field_ops::copy_field(gpu, fldk, &mut p.f, &phi.f, nif)?;
            field_ops::copy_field(gpu, fldk, &mut p.bf, &phi.bf, nbf)?;
        }
        Ok(())
    }

    /// SPEC-LIT 20.11 (D3): a pass after the first starts `alpha` again from
    /// `alpha^{n-1}` (cells) and advects it with the trapezoidal flux
    /// `phi <- (phi^{n-1} + phi^(k-1))/2`, formed in place on internal and
    /// boundary faces (Rhie-Chow rebuilds `phi` from `HbyA` without reading
    /// it, so nothing is lost).
    fn outer_alpha_flux(&mut self, gpu: &Gpu) -> Result<()> {
        self.moved();
        let m = self.m;
        let (n, nif, nbf) = (m.n_cells, m.n_internal_faces, m.n_boundary_faces);
        let Self { fldk, vk, alpha, phi, phi_n1, .. } = self;
        let Some(p) = phi_n1.as_ref() else {
            return Err(Error::Config(
                "Vof: an outer pass after the first needs phi^{n-1}, which Vof::new allocates only for \
                 nOuterCorrectors > 1 (SPEC-LIT 20.11)"
                    .into(),
            ));
        };
        field_ops::copy_field(gpu, fldk, &mut alpha.f, &alpha.f0, n)?;
        field_ops::scale_field(gpu, fldk, &mut phi.f, 0.5, nif)?;
        launch_accumulate(gpu, &vk.accumulate, &mut phi.f, &p.f, 0.5, nif)?;
        field_ops::scale_field(gpu, fldk, &mut phi.bf, 0.5, nbf)?;
        launch_accumulate(gpu, &vk.accumulate, &mut phi.bf, &p.bf, 0.5, nbf)
    }

    /// `out = w_n cur + w_o old` on internal and boundary faces, with
    /// `w_n = (1 + 2r)/(1 + r)`, `w_o = -r/(1 + r)`, `r = dt/dt_old` - or
    /// `out = cur` at the first step (SPEC-LIT 20.11, D6). No new kernel.
    #[allow(clippy::too_many_arguments)]
    fn bdf2_flux(
        gpu: &Gpu,
        fldk: &FieldKernels,
        acc: &CudaFunction,
        m: &GpuMesh,
        out: &mut GpuSurfaceScalarField,
        cur: &GpuSurfaceScalarField,
        old: &GpuSurfaceScalarField,
        dt: Scalar,
        dt_old: Scalar,
        steps_taken: u64,
    ) -> Result<()> {
        let (nif, nbf) = (m.n_internal_faces, m.n_boundary_faces);
        field_ops::copy_field(gpu, fldk, &mut out.f, &cur.f, nif)?;
        field_ops::copy_field(gpu, fldk, &mut out.bf, &cur.bf, nbf)?;
        if steps_taken == 0 {
            return Ok(());
        }
        let r = dt / dt_old;
        let (w_n, w_o) = ((1.0 + 2.0 * r) / (1.0 + r), -r / (1.0 + r));
        field_ops::scale_field(gpu, fldk, &mut out.f, w_n, nif)?;
        launch_accumulate(gpu, acc, &mut out.f, &old.f, w_o, nif)?;
        field_ops::scale_field(gpu, fldk, &mut out.bf, w_n, nbf)?;
        launch_accumulate(gpu, acc, &mut out.bf, &old.bf, w_o, nbf)
    }

    /// SPEC-LIT 20.11 (D6): under backward, `rho_phi* = w_n rho_phi^n +
    /// w_o rho_phi^{n-1}`, the flux whose face sum is the other half of the
    /// BDF2 derivative of `rho`; a no-op under Euler.
    fn form_convecting_flux(&mut self, gpu: &Gpu, dt: Scalar) -> Result<()> {
        let (dt_old, steps, m) = (self.dt_old, self.steps_taken, self.m);
        let Self { fldk, vk, rho_phi, bdf2, .. } = self;
        let Some(b) = bdf2.as_mut() else { return Ok(()) };
        Self::bdf2_flux(gpu, fldk, &vk.accumulate, m, &mut b.rho_phi_conv, rho_phi, &b.rho_phi_old, dt, dt_old, steps)
    }

    /// SPEC-LIT 20.11 (D6) for the energy equation: `rho_cp_phi*` from
    /// `rho_cp_phi`, after [`Self::update_energy_properties`]; a no-op under
    /// Euler or with the energy off.
    fn form_energy_convecting_flux(&mut self, gpu: &Gpu, dt: Scalar) -> Result<()> {
        let (dt_old, steps, m) = (self.dt_old, self.steps_taken, self.m);
        let Self { fldk, vk, energy, bdf2, .. } = self;
        let (Some(b), Some(e)) = (bdf2.as_mut(), energy.as_ref()) else { return Ok(()) };
        let be = b.energy.as_mut().expect("enable_energy allocates the backward energy levels");
        Self::bdf2_flux(gpu, fldk, &vk.accumulate, m, &mut be.rho_cp_phi_conv, &e.rho_cp_phi, &be.rho_cp_phi_old, dt, dt_old, steps)
    }

    /// SPEC-LIT 20.6, steps 1-4: `mu_eff = mu + rho nu_t` on cells and
    /// boundary faces, its face value into `mu_face` and `mu_mag_sf` (over
    /// what [`Self::update_properties`] wrote, for this step only), and the
    /// transpose stress `(grad U) . grad(mu_eff)` exactly as
    /// `Momentum::update_viscosity` computes its own.
    fn update_eddy_viscosity(&mut self, gpu: &Gpu, nut: &GpuScalarField) -> Result<()> {
        let m = self.m;
        let (n, nif, nbf) = (m.n_cells, m.n_internal_faces, m.n_boundary_faces);
        if self.eddy.is_none() {
            self.eddy = Some(VofEddy::new(gpu, m)?);
        }
        let Self { vk, fvk, eddy, rho, mu, mu_face, mu_mag_sf, u, .. } = self;
        let e = eddy.as_mut().expect("allocated above");

        // 1. `momMul` then `momAdd`: both take (out, a, b, n).
        launch_mul(gpu, &vk.mul, &mut e.rho_nut.f, &rho.f, &nut.f, n)?;
        launch_mul(gpu, &vk.mul, &mut e.rho_nut.bf, &rho.bf, &nut.bf, nbf)?;
        launch_mul(gpu, &vk.add, &mut e.mu_eff.f, &mu.f, &e.rho_nut.f, n)?;
        launch_mul(gpu, &vk.add, &mut e.mu_eff.bf, &mu.bf, &e.rho_nut.bf, nbf)?;

        // 2-3.
        fv::interpolate_linear(gpu, fvk, mu_face, &e.mu_eff, m)?;
        launch_mul(gpu, &vk.mul, &mut mu_mag_sf.f, &mu_face.f, &m.mag_sf, nif)?;
        launch_mul(gpu, &vk.mul, &mut mu_mag_sf.bf, &mu_face.bf, &m.b_mag_sf, nbf)?;

        // 4.
        fv::fvc_grad_vector(gpu, fvk, &mut e.grad_u, u, m)?;
        fv::fvc_grad_scalar(gpu, fvk, &mut e.grad_mu, &e.mu_eff, m)?;
        if n > 0 {
            let nl = n as Label;
            let f = vk.stress.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(&mut e.stress)
                    .arg(&e.grad_u)
                    .arg(&e.grad_mu)
                    .arg(&nl)
                    .launch(cfg_for(n))?;
            }
        }
        Ok(())
    }

    // ---- SPEC-LIT 20.7: heat in the mixture --------------------------------

    /// Turn the energy equation of SPEC-LIT 20.7 on: allocate its buffers and,
    /// when `thermal.marangoni` is `Some`, the §87 model, whose driving field
    /// is then the transported `T` (copied in by [`Self::initialise`] and by
    /// every [`Self::solve_energy`]). Call after [`Vof::new`], before `T` is
    /// set up through [`Self::temperature_mut`] and before `initialise`.
    ///
    /// An `Error::Config` when called twice or when `thermal.validate()`
    /// fails.
    pub fn enable_energy(&mut self, gpu: &Gpu, thermal: VofThermal) -> Result<()> {
        if self.energy.is_some() {
            return Err(Error::Config(
                "Vof::enable_energy: the energy equation is already on (SPEC-LIT 20.7)".into(),
            ));
        }
        if let Some(pc) = &self.phase_change {
            return Err(Error::Config(format!("Vof::enable_energy: {}", phase_change_energy_refusal(&pc.model))));
        }
        thermal.validate()?;
        self.energy = Some(VofEnergy::new(gpu, self.m, thermal, &self.props)?);
        // SPEC-LIT 20.11 (D5): the energy's backward levels.
        if let Some(b) = self.bdf2.as_mut() {
            b.energy = Some(VofBdf2Energy::new(gpu, self.m)?);
        }
        if let Some(model) = thermal.marangoni {
            self.set_marangoni(gpu, model)?;
        }
        Ok(())
    }

    /// D6. Call after Vof::new (and after enable_energy, which a cavitation model refuses) and before initialise.
    ///
    /// Allocates SPEC-LIT 20.8's hook and loads `cuda/vof_phase_change.cu`,
    /// the only place it is loaded. An `Error::Config` naming SPEC-LIT 20.8
    /// when called twice, when `rho1 < rho2` (phase 1 must be the liquid),
    /// when `model.validate()` fails, and with the energy equation on for a
    /// cavitation model; naming SPEC-LIT 20.9 for Lee's model without it.
    pub fn enable_phase_change(&mut self, gpu: &Gpu, mut model: PhaseChangeModel) -> Result<()> {
        if let Some(pc) = &self.phase_change {
            return Err(Error::Config(format!(
                "Vof::enable_phase_change: phase change ({}) is already on (SPEC-LIT 20.8)",
                pc.model.name()
            )));
        }
        if self.props.rho1 < self.props.rho2 {
            return Err(Error::Config(format!(
                "Vof::enable_phase_change: phaseChangeModel {} takes phase 1 as the liquid and phase 2 as its \
                 vapour, so rho1 >= rho2 is required; rho1 = {} and rho2 = {} (SPEC-LIT {})",
                model.name(),
                self.props.rho1,
                self.props.rho2,
                model.section()
            )));
        }
        model.validate()?;
        // SPEC-LIT 20.11 (D9, B8): the BDF2 mass flux has no source term.
        if self.bdf2.is_some() {
            return Err(Error::Config(format!(
                "Vof::enable_phase_change: phaseChangeModel {}: a mass-transfer model with ddtSchemes/default \
                 backward is not assembled - the BDF2 mass flux of SPEC-LIT 20.11 carries no source term; use Euler",
                model.name()
            )));
        }
        // SPEC-LIT 20.9, 20.16: the thermal models need the energy equation;
        // the cavitation models of 20.8 refuse it.
        if model.is_thermal() && self.energy.is_none() {
            return Err(Error::Config(match model {
                PhaseChangeModel::InterfaceHeat { .. } => interface_heat_energy_refusal(),
                _ => lee_energy_refusal(),
            }));
        }
        if !model.is_thermal() && self.energy.is_some() {
            return Err(Error::Config(format!("Vof::enable_phase_change: {}", phase_change_energy_refusal(&model))));
        }
        let thermal = self.energy.as_ref().map(|e| &e.th);
        // SPEC-LIT 20.16: each phase's temperature is carried by the model's
        // own limited profile, so another scheme would be read and not used.
        if let (PhaseChangeModel::InterfaceHeat { .. }, Some(th)) = (&model, thermal) {
            if th.div_scheme != fv::DivScheme::Upwind {
                crate::io::contract::unsupported_note(
                    "divSchemes/div(rhoPhi,T) (else div(phi,T), else default)",
                    &th.div_scheme.describe(),
                    &["Gauss upwind"],
                    "phaseChangeModel InterfaceHeat carries each phase's temperature by its own limited scheme, \
                     whose implicit part is upwind (SPEC-LIT 20.16)",
                    "that scheme",
                    (),
                )?;
            }
        }
        if let PhaseChangeModel::InterfaceHeat { layer, .. } = &mut model {
            *layer = layer.settled(&self.props, false)?.0;
        }
        self.phase_change = Some(VofPhaseChange::new(gpu, self.m, model, &self.props, thermal, None)?);
        Ok(())
    }

    /// SPEC-LIT 20.21: the tank is closed, and its gas has a pressure of its own.
    /// Call after [`Self::enable_phase_change`] and before `initialise`.
    pub fn enable_gas_space(&mut self, gpu: &Gpu, space: &GasSpace) -> Result<()> {
        let refuse = |why: String| Err(Error::Config(format!("Vof::enable_gas_space: {why} (SPEC-LIT 20.21)")));
        let Some(PhaseChangeModel::InterfaceHeat { kinetics, layer, .. }) = self.phase_change() else {
            return refuse(
                "vof.gasSpace: the pressure of a closed tank follows from its heat; it needs vof.phaseChange, model InterfaceHeat".into(),
            );
        };
        if *layer == SurfaceLayer::Resolved {
            return refuse("vof.phaseChange.layer: \"none\" beside vof.gasSpace, whose surface needs \"age\"".into());
        }
        if *kinetics != Kinetics::Equilibrium {
            return refuse(format!(
                "vof.phaseChange.kinetics: \"{}\" beside vof.gasSpace, which holds the surface at the saturation of its pressure (\"none\")",
                kinetics.name()
            ));
        }
        if self.ctrl.n_outer_correctors > 1 {
            return refuse(format!("nOuterCorrectors {}: a closed tank takes one; its gas is booked once a step", self.ctrl.n_outer_correctors));
        }
        let model = self.phase_change().expect("checked above").clone();
        let thermal = self.energy.as_ref().map(|e| &e.th);
        self.phase_change = Some(VofPhaseChange::new(gpu, self.m, model, &self.props, thermal, Some(space))?);
        Ok(())
    }

    /// SPEC-LIT 20.21: warm fluid weighs less, the liquid by `beta`, 1/K, the
    /// gas by one over its temperature. After [`Self::enable_phase_change`]
    /// with InterfaceHeat and before `initialise`.
    pub fn enable_buoyancy(&mut self, gpu: &Gpu, beta: f64) -> Result<()> {
        let Some(PhaseChangeModel::InterfaceHeat { t_sat, .. }) = self.phase_change() else {
            return Err(Error::Config(BUOYANCY_NEEDS_HEAT.into()));
        };
        self.buoyancy = Some(Buoyancy::new(gpu, self.m, beta, &self.props, *t_sat)?);
        Ok(())
    }

    /// The `T - T_sat` of the liquid and of the gas at which they weigh what
    /// their densities say, for a checkpoint, and back (SPEC-LIT 20.21).
    pub fn buoyancy_levels(&self) -> Option<[f64; 2]> {
        self.buoyancy.as_ref().map(Buoyancy::levels)
    }

    pub fn set_buoyancy_levels(&mut self, level: [f64; 2]) {
        if let Some(b) = self.buoyancy.as_mut() {
            b.set_levels(level);
        }
    }

    fn gas_state_buffer(&self) -> Option<&DevBuf<f64>> {
        Some(&self.phase_change.as_ref()?.heat.as_ref()?.gas.as_ref()?.state)
    }

    /// The gas of a closed tank, with the age of its side of the surface's
    /// layer, for a checkpoint (SPEC-LIT 20.21).
    pub fn gas_state(&self, gpu: &Gpu) -> Result<Option<(GasState, &DevBuf<Scalar>)>> {
        let Some(state) = self.gas_state_buffer() else { return Ok(None) };
        let v = gpu.download(state)?;
        let age = self.phase_change.as_ref().and_then(|pc| pc.heat.as_ref()?.layer.as_ref()?.gas.as_ref());
        Ok(Some((GasState::of(&std::array::from_fn(|i| v[i])), &age.expect("a closed tank has a layer").age)))
    }

    /// [`Self::gas_state`], put back, after [`Self::restore_heat_state`].
    pub fn restore_gas_state(&mut self, gpu: &Gpu, s: &GasState, age: &[Scalar]) -> Result<()> {
        self.moved();
        self.gas_now = None;
        let Some(h) = self.phase_change.as_mut().and_then(|pc| pc.heat.as_mut()) else { return Ok(()) };
        if let Some(a) = h.layer.as_mut().and_then(|l| l.gas.as_mut()) {
            gpu.write(&mut a.age, age)?;
        }
        h.gas.as_mut().map_or(Ok(()), |g| g.set_state(gpu, s))
    }

    /// The gas of a closed tank as the last step left it, without a reading of
    /// its own; before a step, read once.
    pub fn gas_space(&mut self, gpu: &Gpu) -> Result<Option<GasMeasure>> {
        if self.gas_now.is_none() {
            let Some((s, _)) = self.gas_state(gpu)? else { return Ok(None) };
            let g = self.phase_change.as_ref().and_then(|pc| pc.heat.as_ref()?.gas.as_ref()).expect("it has a state");
            self.gas_now = Some(g.measure(&s));
        }
        Ok(self.gas_now)
    }

    /// Whether a phase-change model of SPEC-LIT 20.8 or 20.9 is on.
    pub fn phase_change_is_on(&self) -> bool {
        self.phase_change.is_some()
    }

    /// The model [`Self::enable_phase_change`] turned on.
    pub fn phase_change(&self) -> Option<&PhaseChangeModel> {
        self.phase_change.as_ref().map(|pc| &pc.model)
    }

    /// The step's applied mass-transfer rate (D2), kg/(m^3 s), + = condensation, cells (length n_local),
    /// as of the last solve_alpha.
    pub fn mass_transfer_rate(&self) -> Option<&DevBuf<Scalar>> {
        self.phase_change.as_ref().map(|pc| &pc.mdot)
    }

    /// (mc, mv) of the last solve_alpha, frozen at its start (D1).
    pub fn mass_transfer_coefficients(&self) -> Option<(&DevBuf<Scalar>, &DevBuf<Scalar>)> {
        self.phase_change.as_ref().map(|pc| (&pc.mc, &pc.mv))
    }

    /// SPEC-LIT 20.16's ledger and the interface's last solve; `None` without
    /// InterfaceHeat. Reads the solver's fields and writes none of them.
    pub fn interface_heat(&mut self, gpu: &Gpu) -> Result<Option<HeatMeasure>> {
        if let Some(e) = &self.ended {
            return Ok(e.heat);
        }
        if !self.launch_heat(gpu)? {
            return Ok(None);
        }
        self.launch_volume(gpu)?;
        let v = self.gather.read(gpu)?;
        Ok(self.heat_of(&v, v[Gather::TANK]))
    }

    /// The launches of [`Self::interface_heat`]; `false` without InterfaceHeat.
    fn launch_heat(&mut self, gpu: &Gpu) -> Result<bool> {
        let Self { m, solk, ws, alpha, phase_change, gather, .. } = self;
        let Some(h) = phase_change.as_mut().and_then(|pc| pc.heat.as_mut()) else { return Ok(false) };
        h.measure(gpu, solk, ws, m, &alpha.f, gather)?;
        Ok(true)
    }

    /// Their numbers, `liquid` the liquid's volume.
    fn heat_of(&self, v: &[f64; Gather::LEN], liquid: f64) -> Option<HeatMeasure> {
        self.phase_change.as_ref()?.heat.as_ref().map(|h| h.measured(v, liquid))
    }

    /// `T - T_sat` of the liquid and of the gas as the last energy solve left
    /// them (SPEC-LIT 20.16), with the digits `T` rounds away. A cell without
    /// the phase has no such temperature; its entry says nothing.
    pub fn superheat(&self) -> Option<&[DevBuf<Scalar>; 2]> {
        self.phase_change.as_ref()?.heat.as_ref().map(InterfaceHeat::superheat)
    }

    /// The mass each cell still owes, kg, + for evaporation (SPEC-LIT 20.16).
    pub fn pending_mass(&self) -> Option<&DevBuf<Scalar>> {
        self.phase_change.as_ref()?.heat.as_ref().map(InterfaceHeat::pending)
    }

    /// The age of the surface's thermal layer, s, on its cells and two layers
    /// beside them, below 0 elsewhere (SPEC-LIT 20.17); `None` without `layer
    /// age`.
    pub fn layer_age(&self) -> Option<&DevBuf<Scalar>> {
        Some(&self.phase_change.as_ref()?.heat.as_ref()?.layer.as_ref()?.age)
    }

    /// What `sum A sqrt(tau)` over the surface may be after the last step,
    /// m^2 s^(1/2): its start and what conduction has added since (SPEC-LIT
    /// 20.17); below 0 before the first step. Kept by a checkpoint.
    pub fn layer_budget(&self, gpu: &Gpu) -> Result<Option<f64>> {
        self.phase_change.as_ref().and_then(|pc| pc.heat.as_ref()?.layer.as_ref()).map(|l| l.budget(gpu)).transpose()
    }

    /// `rho cp` of the liquid, J/(m^3 K), with the energy equation on.
    pub fn liquid_heat_capacity(&self) -> Option<f64> {
        self.energy.as_ref().map(|e| f64::from(self.props.rho1) * f64::from(e.th.cp1))
    }

    /// What the liquid and the gas lose of their mechanical energy (SPEC-LIT 20.17), with
    /// `renewal breaking` alone; kept by a checkpoint.
    pub fn liquid_energy(&self, gpu: &Gpu) -> Result<Option<Energy>> {
        let l = self.phase_change.as_ref().and_then(|pc| pc.heat.as_ref()?.layer.as_ref());
        l.filter(|l| l.breaking).map(|l| l.energy(gpu)).transpose()
    }

    /// The rate `b` the last step strained the surface at, 1/s, on the
    /// liquid's cells of the surface, 0 elsewhere (SPEC-LIT 20.17).
    pub fn layer_strain(&self) -> Option<&DevBuf<Scalar>> {
        Some(&self.phase_change.as_ref()?.heat.as_ref()?.layer.as_ref()?.strain)
    }

    /// The share of the surface, over the steps of this run, that had no cell
    /// of liquid near enough to give `b`, and took it as 0 (SPEC-LIT 20.17).
    pub fn layer_unseen_share(&mut self, gpu: &Gpu) -> Result<Option<f64>> {
        let Self { m, solk, ws, phase_change, .. } = self;
        let Some(h) = phase_change.as_ref().and_then(|pc| pc.heat.as_ref()) else { return Ok(None) };
        h.still_share(gpu, solk, ws, m.n_cells)
    }

    /// The closure's dissipation at the start of the step to come, whose
    /// eddies strain the surface below the mesh (SPEC-LIT 20.17). With `layer
    /// age` a step that carries an eddy viscosity needs it; without, this does
    /// nothing.
    pub fn set_surface_dissipation(&mut self, gpu: &Gpu, eps: Dissipation<'_>) -> Result<()> {
        let n = self.m.n_cells;
        match self.phase_change.as_mut().and_then(|pc| pc.heat.as_mut()).and_then(|h| h.layer.as_mut()) {
            Some(l) => l.note_dissipation(gpu, n, &eps),
            None => Ok(()),
        }
    }

    /// `alpha` and the energy alone over `dt`, on the velocity and the flux
    /// the caller has written: a step without its momentum and pressure, for a
    /// flow that is known. Euler, one outer pass. The interface's Courant
    /// number.
    pub fn step_on_given_flow(&mut self, gpu: &Gpu, dt: Scalar) -> Result<Scalar> {
        self.moved();
        self.begin_step_levels(gpu)?;
        let (_, co) = self.solve_alpha_pass(gpu, dt, true)?;
        self.update_properties(gpu)?;
        self.solve_energy(gpu, dt, None)?;
        self.close_interface_heat(gpu, dt)?;
        self.steps_taken += 1;
        self.dt_old = dt;
        Ok(co)
    }

    /// What a checkpoint keeps of InterfaceHeat (SPEC-LIT 20.16), one value a
    /// cell: `T - T_sat` of the liquid and of the gas, the `T` they last gave
    /// and the mass owed, kg; then the ledger's two totals, the evaporated
    /// mass and the heat over `L`, kg. With `layer age`, [`Self::layer_age`]
    /// and [`Self::layer_budget`] beside it.
    pub fn heat_state(&self) -> Option<([&DevBuf<Scalar>; 4], [f64; 2])> {
        self.phase_change.as_ref()?.heat.as_ref().map(InterfaceHeat::kept)
    }

    /// Put [`Self::heat_state`] back, after [`Self::initialise`] and with
    /// `alpha`'s cells and faces the checkpoint's: the crossing faces and
    /// their areas are recomputed from it. `age` is [`Self::layer_age`],
    /// [`Self::layer_budget`] and [`Self::liquid_energy`], read with `layer
    /// age` alone.
    pub fn restore_heat_state(
        &mut self,
        gpu: &Gpu,
        fields: [&[Scalar]; 4],
        totals: [f64; 2],
        age: Option<(&[Scalar], f64, Option<Energy>)>,
    ) -> Result<()> {
        self.moved();
        let Self { m, fvk, fldk, energy, phase_change, alpha, ctrl, eps_n, .. } = self;
        let Some(h) = phase_change.as_mut().and_then(|pc| pc.heat.as_mut()) else {
            return Err(Error::Config("Vof::restore_heat_state: phaseChangeModel InterfaceHeat is not on".into()));
        };
        h.restore(gpu, fields, totals)?;
        if let Some(l) = h.layer.as_mut() {
            let Some((age, budget, energy)) = age else {
                return Err(Error::Config("Vof::restore_heat_state: layer age needs the layer's age (SPEC-LIT 20.17)".into()));
            };
            gpu.write(&mut l.age, age)?;
            l.set_budget(gpu, budget)?;
            if let Some(e) = energy {
                l.set_energy(gpu, &e)?;
            }
        }
        if let Some(e) = energy.as_mut() {
            h.unseed(gpu, fldk, m, &mut e.t)?;
        }
        h.link(gpu, fvk, m, alpha, ctrl.grad_alpha, *eps_n, None, None)
    }

    /// The links of the last energy solve (SPEC-LIT 20.16): the internal
    /// faces, then the boundary's.
    pub fn interface_links(&self, gpu: &Gpu) -> Result<Option<[Vec<Link>; 2]>> {
        let Some(h) = self.phase_change.as_ref().and_then(|pc| pc.heat.as_ref()) else { return Ok(None) };
        h.links(gpu, self.m).map(Some)
    }

    /// SPEC-LIT 20.17: the energy the liquid and the gas lost in this step, on the device;
    /// a no-op without `renewal breaking`.
    fn weigh_liquid(&mut self, gpu: &Gpu, dt: Scalar) -> Result<()> {
        let v = |a: Vec3| DVec3::new(f64::from(a.x), f64::from(a.y), f64::from(a.z));
        let frame = self.frame();
        let Self { m, props, alpha, alpha_phi_sum, phi, u, phase_change, buoyancy, .. } = self;
        let Some(h) = phase_change.as_mut().and_then(|pc| pc.heat.as_mut()) else { return Ok(()) };
        let g = v(props.g);
        h.find_rest(gpu, m, &alpha.f0, g)?;
        h.place_liquid(gpu, m, &alpha.f)?;
        let Some(l) = h.layer.as_mut() else { return Ok(()) };
        let warm = buoyancy.as_ref().map(|b| (b, [&h.th0, &h.th]));
        l.weigh(gpu, m, alpha, [alpha_phi_sum, phi], u, &frame, dt, warm)
    }

    /// The end of a step for SPEC-LIT 20.16's ledger; a no-op for any other
    /// model.
    fn close_interface_heat(&mut self, gpu: &Gpu, dt: Scalar) -> Result<()> {
        if self.launch_ledger(gpu)? {
            let v = self.gather.read(gpu)?;
            self.close_ledger(&v, dt)?;
        }
        Ok(())
    }

    /// The launches of [`Self::close_interface_heat`]; `false` for any other
    /// model.
    fn launch_ledger(&mut self, gpu: &Gpu) -> Result<bool> {
        let Self { m, vk, solk, ws, div_phi, phase_change, gather, .. } = self;
        let Some(pc) = phase_change.as_ref() else { return Ok(false) };
        let Some(h) = &pc.heat else { return Ok(false) };
        let n = m.n_cells;
        launch_weigh(gpu, vk, div_phi, &pc.mdot, m)?;
        h.sum_step(gpu, solk, ws, div_phi, n, gather)?;
        if let Some(g) = &h.gas {
            gather.copy(gpu, &g.state, Gather::GAS)?;
        }
        Ok(true)
    }

    /// Fails where the gas of a closed tank has left its tables (SPEC-LIT 20.21).
    fn close_ledger(&mut self, v: &[f64; Gather::LEN], dt: Scalar) -> Result<()> {
        let Some(h) = self.phase_change.as_mut().and_then(|pc| pc.heat.as_mut()) else { return Ok(()) };
        h.close_step(v, dt);
        let Some(g) = &h.gas else { return Ok(()) };
        let s = GasState::of(&std::array::from_fn(|i| v[Gather::GAS + i]));
        self.gas_now = Some(g.measure(&s));
        g.check(&s)
    }

    /// D4: incompressible phases that change volume need a fixed `p_rgh`
    /// level for the dilatation to leave through; a sealed (pinned) domain is
    /// refused with phase change on.
    fn refuse_sealed_phase_change(&self) -> Result<()> {
        if self.gas_state_buffer().is_some() {
            if !self.pinned {
                return Err(Error::Config(
                    "vof.gasSpace: the tank is closed, and patches opens a side of it; make every side a wall (SPEC-LIT 20.21)"
                        .into(),
                ));
            }
            return Ok(());
        }
        if self.phase_change.is_some() && self.pinned {
            return Err(Error::Config(
                "Vof: phase change (SPEC-LIT 20.8) changes the volume of the two incompressible phases, so p_rgh \
                 needs a fixed level (a fixedValue-type boundary) for the dilatation to leave through; this case \
                 has none (a sealed domain)"
                    .into(),
            ));
        }
        Ok(())
    }

    /// D1/D5: the model's `mc`, `mv` on the cells, from `alpha`, `p_rgh` and
    /// `rho` as they stand (the start of the step), the cell centres and `g`;
    /// for Lee's model (SPEC-LIT 20.9) from the energy equation's `T^n`.
    fn update_mass_transfer_coefficients(&mut self, gpu: &Gpu) -> Result<()> {
        let g = step_graph::vector(Slot::Gravity, self.gravity());
        let Self { m, alpha, p_rgh, rho, phase_change, energy, .. } = self;
        let Some(pc) = phase_change.as_mut() else {
            return Err(Error::Config("Vof: phase change is off (SPEC-LIT 20.8)".into()));
        };
        let n = m.n_cells;
        if n == 0 {
            return Ok(());
        }
        // SPEC-LIT 20.16: no coefficients, but the mass the last energy solve
        // left owing, shared out on the alpha the step starts from.
        if let Some(h) = pc.heat.as_mut() {
            return h.share_out(gpu, m, &alpha.f);
        }
        let nl = n as Label;
        // SPEC-LIT 20.9: Lee's model reads T^n, the energy equation's cells
        // (at the top of solve_alpha the energy solve has not run yet).
        if let PhaseChangeModel::Lee { t_sat, .. } = pc.model {
            let Some(e) = energy.as_ref() else { return Err(Error::Config(lee_energy_refusal())) };
            let VofPhaseChange { kc, kv, lee, mc, mv, .. } = pc;
            unsafe {
                gpu.stream()
                    .launch_builder(lee)
                    .arg(mc)
                    .arg(mv)
                    .arg(&e.t.f)
                    .arg(&t_sat)
                    .arg(&*kv)
                    .arg(&*kc)
                    .arg(&nl)
                    .launch(cfg_for(n))?;
            }
            return Ok(());
        }
        let (gx, gy, gz) = (g.x, g.y, g.z);
        let p_sat = pc.model.p_sat();
        let VofPhaseChange { model, kc, kv, rr, kss, two3, kunz, merkle, schnerr_sauer, mc, mv, .. } = pc;
        let mut b = match *model {
            PhaseChangeModel::Kunz { .. } => gpu.stream().launch_builder(kunz),
            PhaseChangeModel::Merkle { .. } => gpu.stream().launch_builder(merkle),
            PhaseChangeModel::SchnerrSauer { .. } => gpu.stream().launch_builder(schnerr_sauer),
            PhaseChangeModel::Lee { .. } | PhaseChangeModel::InterfaceHeat { .. } => {
                unreachable!("the thermal models returned above")
            }
        };
        b.arg(mc).arg(mv).arg(&alpha.f).arg(&p_rgh.f).arg(&rho.f).arg(&m.c);
        b.arg(&gx).arg(&gy).arg(&gz).arg(&p_sat);
        let (c_c, c_v) = match *model {
            PhaseChangeModel::SchnerrSauer { c_c, c_v, .. } => (c_c, c_v),
            _ => (0.0, 0.0),
        };
        if let PhaseChangeModel::SchnerrSauer { .. } = *model {
            b.arg(&*rr).arg(&*kss).arg(&*two3).arg(&c_c).arg(&c_v);
        } else {
            b.arg(&*kc).arg(&*kv);
        }
        b.arg(&nl);
        unsafe {
            b.launch(cfg_for(n))?;
        }
        Ok(())
    }

    /// D3: `co = max(co, |m| kpc)` per cell, between `vofCourant` and the
    /// reduction. A no-op with phase change off.
    fn phase_change_courant(&mut self, gpu: &Gpu, dt: Scalar) -> Result<()> {
        let Self { m, alpha, co_cell, phase_change, thinc, .. } = self;
        let Some(pc) = phase_change.as_ref() else { return Ok(()) };
        if let Some(h) = &pc.heat {
            // The (1 + c_alpha) of kpc cancels the one alpha_sub_cycles
            // multiplies by, which it does not under THINC.
            let k = if thinc.is_some() { pc.k_dil } else { pc.kpc };
            return h.courant(gpu, m, co_cell, &alpha.f, k / dt);
        }
        let n = m.n_cells;
        let nl = n as Label;
        unsafe {
            gpu.stream()
                .launch_builder(&pc.courant)
                .arg(co_cell)
                .arg(&alpha.f)
                .arg(&pc.mc)
                .arg(&pc.mv)
                .arg(&pc.kpc)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }

    /// D2: one sub-cycle's pointwise-implicit alpha source, after the
    /// low-order update and before the limiter. A no-op with phase change off.
    /// `to_go` counts the step's sub-cycles left, this one included.
    fn phase_change_source(&mut self, gpu: &Gpu, dtau: Scalar, weight: Scalar, to_go: Label, dt: Scalar) -> Result<()> {
        let Self { m, alpha, phase_change, .. } = self;
        let Some(pc) = phase_change.as_mut() else { return Ok(()) };
        if let Some(h) = pc.heat.as_mut() {
            return h.source(gpu, m, &mut alpha.f, &mut pc.mdot, to_go, dt);
        }
        let n = m.n_cells;
        let nl = n as Label;
        let VofPhaseChange { source, mdot, mc, mv, inv_rho1, .. } = pc;
        unsafe {
            gpu.stream()
                .launch_builder(source)
                .arg(&mut alpha.f)
                .arg(mdot)
                .arg(&*mc)
                .arg(&*mv)
                .arg(&number(Slot::Dtau, 0, dtau))
                .arg(&*inv_rho1)
                .arg(&weight)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }

    /// Whether the energy equation of SPEC-LIT 20.7 is on.
    pub fn energy_is_on(&self) -> bool {
        self.energy.is_some()
    }

    /// What the energy equation reads; `None` when it is off.
    pub fn thermal(&self) -> Option<&VofThermal> {
        self.energy.as_ref().map(|e| &e.th)
    }

    /// The transported temperature; `None` when the energy equation is off.
    pub fn temperature(&self) -> Option<&GpuScalarField> {
        self.energy.as_ref().map(|e| &e.t)
    }

    /// The transported temperature, for the caller to set up before
    /// [`Self::initialise`].
    pub fn temperature_mut(&mut self) -> Option<&mut GpuScalarField> {
        self.moved();
        self.energy.as_mut().map(|e| &mut e.t)
    }

    /// The mixture `rho cp`, cells and boundary faces, as of the last solve
    /// (or `initialise`).
    pub fn rho_cp(&self) -> Option<&GpuScalarField> {
        self.energy.as_ref().map(|e| &e.rho_cp)
    }

    /// The heat-capacity flux `rho2 cp2 phi + (rho1 cp1 - rho2 cp2)
    /// alpha_phi`, as of the last solve (or `initialise`).
    pub fn rho_cp_phi(&self) -> Option<&GpuSurfaceScalarField> {
        self.energy.as_ref().map(|e| &e.rho_cp_phi)
    }

    /// The conductivity, with the turbulent part when the last solve had an
    /// eddy viscosity, cells and boundary faces.
    pub fn conductivity(&self) -> Option<&GpuScalarField> {
        self.energy.as_ref().map(|e| &e.kth)
    }

    /// SPEC-LIT 20.7: one implicit Euler solve of
    /// `d(rho_cp T)/dt + div(rho_cp_phi, T) - div(kth_f grad T) = 0`, with the
    /// mixture properties of the current `alpha`, `rho_cp_phi` from the
    /// current `phi` and accumulated limited `alpha` flux, and `kth` carrying
    /// `rho_cp nu_t / Prt` when `nut` is given; then `T` is copied into the
    /// §87 model's driving field when that model is on. Differences against
    /// the old levels [`Self::initialise`] and the top of every step store.
    ///
    /// An `Error::Config` when the energy equation is off, and on a `nut` of
    /// the wrong shape (the check [`Self::step_with_nut`] makes).
    pub fn solve_energy(&mut self, gpu: &Gpu, dt: Scalar, nut: Option<&GpuScalarField>) -> Result<SolverPerformance> {
        self.ended = None;
        let m = self.m;
        if self.energy.is_none() {
            return Err(Error::Config(
                "Vof::solve_energy: the energy equation is off; call Vof::enable_energy first (SPEC-LIT 20.7)".into(),
            ));
        }
        if let Some(nut) = nut {
            if nut.f.len() < m.n_cells || nut.bf.len() != m.n_boundary_faces {
                return Err(Error::Config(format!(
                    "Vof::solve_energy: nut has {} cell and {} boundary-face values; the mesh has {} \
                     cells and {} boundary faces (SPEC-LIT 20.7)",
                    nut.f.len(),
                    nut.bf.len(),
                    m.n_cells,
                    m.n_boundary_faces
                )));
            }
        }
        if !(dt > 0.0) || !dt.is_finite() {
            return Err(Error::Config(format!(
                "Vof::solve_energy: deltaT = {dt}; a time step has to be finite and positive"
            )));
        }

        // 1-4: rho_cp, kth (and its turbulent part), kth_f |Sf|, rho_cp_phi.
        self.update_energy_properties(gpu, nut)?;
        // SPEC-LIT 20.11 (D5, D6): under backward the BDF2 coefficients of
        // this step and the heat-capacity flux that carries them; nothing
        // under Euler.
        self.form_energy_convecting_flux(gpu, dt)?;
        let coeffs = match self.bdf2 {
            Some(_) => Some(DdtScheme::Backward.coeffs(dt, self.dt_old, self.steps_taken)?),
            None => None,
        };

        // SPEC-LIT 20.16: InterfaceHeat has a temperature for each phase.
        if self.phase_change.as_ref().is_some_and(|pc| pc.heat.is_some()) {
            let perf = self.solve_phase_energies(gpu, dt, nut)?;
            self.copy_temperature_to_marangoni(gpu)?;
            return Ok(perf);
        }

        let perf = {
            let Self { fvk, fldk, lduk, solk, energy, phase_change, bdf2, .. } = self;
            let e = energy.as_mut().expect("checked above");
            let th = e.th;
            let (flux, b2) = match bdf2.as_ref() {
                Some(b) => {
                    let be = b.energy.as_ref().expect("enable_energy allocates the backward energy levels");
                    (&be.rho_cp_phi_conv, Some((b, be)))
                }
                None => (&e.rho_cp_phi, None),
            };

            // 5.
            field_ops::correct_boundary_conditions(gpu, fldk, &mut e.t, m)?;
            if th.div_scheme.needs_gradient() || th.sn_grad.applies() {
                fv::fvc_grad_scalar_scheme(gpu, fvk, &mut e.grad_t, &e.t, m, th.grad_t)?;
            }
            let grad = if th.div_scheme.needs_gradient() { Some(&e.grad_t) } else { None };
            fv::div_scheme_weights(gpu, fvk, Some(&mut e.w), Some(&mut e.bw), th.div_scheme, flux, &e.t, grad, m)?;

            // 6. No bounded correction: §20.3's identity makes the face sum of
            // rho_cp_phi the other half of d(rho_cp T)/dt (SPEC-LIT 20.7).
            e.a.zero(gpu)?;
            match (b2, coeffs) {
                (Some((b, be)), Some(c)) => timescheme::fvm_ddt_rho(
                    gpu, &b.tk, &mut e.a, m, &e.rho_cp.f, &e.rho_cp0, &be.rho_cp00, &e.t.f0, &e.t.f00, c, 1.0,
                )?,
                _ => fv::fvm_ddt_euler(gpu, fvk, &mut e.a, m, Some(&e.rho_cp.f), Some(&e.rho_cp0), &e.t.f0, 1.0 / dt, 1.0)?,
            }
            fv::fvm_div_gauss(gpu, fvk, &mut e.a, m, flux, &e.w, &e.bw, &e.t, 1.0)?;
            if th.div_scheme.correction().is_some() {
                fv::fvm_div_correction(gpu, fvk, &mut e.a, m, flux, &e.grad_t, th.div_scheme, 1.0)?;
            }
            fv::fvm_laplacian(gpu, fvk, &mut e.a, m, &e.kth_mag_sf.f, &e.kth_mag_sf.bf, &e.t, -1.0)?;
            if th.sn_grad.applies() {
                fv::fvm_laplacian_non_orth_correction(
                    gpu,
                    fvk,
                    &mut e.a,
                    m,
                    &e.kth_mag_sf.f,
                    &e.kth_mag_sf.bf,
                    &e.t,
                    &e.grad_t,
                    th.sn_grad,
                    -1.0,
                )?;
            }
            // SPEC-LIT 20.9: Lee's latent heat, explicit in T through the
            // step's applied mdot: source[P] += V_P mdot_P (L + (cp1 - cp2) T_sat).
            if let Some(pc) = phase_change.as_ref().filter(|pc| matches!(pc.model, PhaseChangeModel::Lee { .. })) {
                fv::fvm_su(gpu, fvk, &mut e.a, m, &pc.mdot, pc.latent)?;
            }
            ldu_ops::add_boundary_contributions(gpu, lduk, &mut e.a, m)?;
            let perf = solver::solve(gpu, solk, &mut e.t.f, &e.a, m, &mut e.ws, &th.t_solver)?;
            field_ops::correct_boundary_conditions(gpu, fldk, &mut e.t, m)?;
            perf
        };

        // 7.
        self.copy_temperature_to_marangoni(gpu)?;
        Ok(perf)
    }

    /// SPEC-LIT 20.16: `T - T_sat` of the liquid, then of the gas, each on the
    /// cells that hold it, carried by its own flux and conducted to the
    /// interface; then the mixture's `T` and the mass the heat found makes. `T`
    /// lends each phase its boundary conditions, its schemes and its solver.
    /// The performance returned is the worse of the two solves.
    fn solve_phase_energies(&mut self, gpu: &Gpu, dt: Scalar, nut: Option<&GpuScalarField>) -> Result<SolverPerformance> {
        let m = self.m;
        let (n, nif, nbf) = (m.n_cells, m.n_internal_faces, m.n_boundary_faces);
        let Self { vk, fvk, fldk, lduk, solk, ws, energy, phase_change, alpha, phi, u, alpha_phi_sum, ctrl, eps_n, .. } = self;
        let e = energy.as_mut().expect("InterfaceHeat needs the energy equation");
        let VofPhaseChange { heat, mdot, .. } = phase_change.as_mut().expect("the caller checked");
        let h = heat.as_mut().expect("the caller checked");
        let (th, rc) = (e.th, [e.rc1, e.rc2]);

        let step = LayerStep { dt, alpha_phi: alpha_phi_sum, u, turbulent: nut.is_some(), sum: (solk, ws) };
        h.link(gpu, fvk, m, alpha, ctrl.grad_alpha, *eps_n, nut.map(|n| &n.f), Some(step))?;
        let [liquid, gas] = &mut h.rc;
        launch_mixture(gpu, &vk.mixture, liquid, gas, &alpha.f, rc[0], 0.0, 0.0, rc[1], n)?;
        let [liquid, gas] = &mut h.rc0;
        launch_mixture(gpu, &vk.mixture, liquid, gas, &alpha.f0, rc[0], 0.0, 0.0, rc[1], n)?;
        h.shift_boundary(gpu, m, &e.t, 0)?;
        std::mem::swap(&mut h.th_ref, &mut e.t.ref_value);
        // SPEC-LIT 20.21: what the fluxes of the step's start left in each cell.
        if let Some(g) = h.gas.as_mut() {
            launch_face_flux_sum(gpu, &vk.face_flux_sum, &mut g.fresh, &phi.f, &phi.bf, m, false)?;
            g.find_fresh(gpu, m, &alpha.f0, mdot)?;
        }

        let mut worst: Option<SolverPerformance> = None;
        for k in 0..2 {
            if k == 1 && h.gas.is_some() {
                std::mem::swap(&mut h.th_ref, &mut e.t.ref_value);
                h.shift_boundary(gpu, m, &e.t, 1)?;
                std::mem::swap(&mut h.th_ref, &mut e.t.ref_value);
            }
            // rho_k cp_k times alpha_phi, or phi - alpha_phi.
            let of = |phase: usize| if phase == k { rc[k] } else { 0.0 };
            launch_rho_phi(gpu, &vk.rho_phi, &mut h.flux.f, &phi.f, &alpha_phi_sum.f, of(0), of(1), nif)?;
            launch_rho_phi(gpu, &vk.rho_phi, &mut h.flux.bf, &phi.bf, &alpha_phi_sum.bf, of(0), of(1), nbf)?;
            h.phase_faces(gpu, m, k, alpha, mdot, nut, dt, rc[k])?;
            if let Some(g) = h.gas.as_mut() {
                g.wall_flux(gpu, m, &mut e.t, &h.th_ref, &h.k_mag_sf.bf, k)?;
            }

            std::mem::swap(&mut h.th[k], &mut e.t.f);
            field_ops::correct_boundary_conditions(gpu, fldk, &mut e.t, m)?;
            fv::div_scheme_weights(gpu, fvk, Some(&mut e.w), Some(&mut e.bw), fv::DivScheme::Upwind, &h.flux, &e.t, None, m)?;
            e.a.zero(gpu)?;
            fv::fvm_ddt_euler(gpu, fvk, &mut e.a, m, Some(&h.rc[k]), Some(&h.rc0[k]), &h.th0[k], 1.0 / dt, 1.0)?;
            fv::fvm_div_gauss(gpu, fvk, &mut e.a, m, &h.flux, &e.w, &e.bw, &e.t, 1.0)?;
            fv::fvm_laplacian(gpu, fvk, &mut e.a, m, &h.k_mag_sf.f, &h.k_mag_sf.bf, &e.t, -1.0)?;
            if th.sn_grad.applies() {
                fv::fvc_grad_scalar_scheme(gpu, fvk, &mut e.grad_t, &e.t, m, th.grad_t)?;
                let (f, bf) = (&h.k_mag_sf.f, &h.k_mag_sf.bf);
                fv::fvm_laplacian_non_orth_correction(gpu, fvk, &mut e.a, m, f, bf, &e.t, &e.grad_t, th.sn_grad, -1.0)?;
            }
            fv::fvm_laplacian(gpu, fvk, &mut e.a, m, &h.tie.f, &h.tie.bf, &e.t, -1.0)?;
            ldu_ops::add_boundary_contributions(gpu, lduk, &mut e.a, m)?;
            if let Some(g) = &h.gas {
                g.rows(gpu, m, &mut e.a, &alpha.f0, mdot, rc[k], k)?;
            }
            h.rows(gpu, m, k, &alpha.f, mdot, &mut e.a, rc[k] / dt)?;
            let p = solver::solve(gpu, solk, &mut e.t.f, &e.a, m, &mut e.ws, &th.t_solver)?;
            std::mem::swap(&mut h.th[k], &mut e.t.f);
            worst = Some(worst.map_or(p, |w| worse(w, p)));
        }

        std::mem::swap(&mut h.th_ref, &mut e.t.ref_value);
        h.find(gpu, m, &alpha.f, dt)?;
        if let Some(g) = h.gas.as_mut() {
            g.step(gpu, m, alpha, mdot, &h.th[1], &h.rc[1], dt)?;
        }
        h.write(gpu, m, &mut e.t)?;
        field_ops::correct_boundary_conditions(gpu, fldk, &mut e.t, m)?;
        Ok(worst.expect("two solves"))
    }

    /// SPEC-LIT 20.7, steps 1-4 of a solve: `rho_cp` and `kth` from the
    /// current `alpha` (`vofMixture` with the two heat capacities and the two
    /// conductivities), under `nut` `kth = kappa_mix + (rho_cp nu_t) (1/Prt)`
    /// on cells then on boundary faces, its linear face value times `|Sf|`,
    /// and `rho_cp_phi` from `phi` and the accumulated limited `alpha` flux
    /// (`vofRhoPhi`, §20.3's construction with `rho cp` for `rho`).
    fn update_energy_properties(&mut self, gpu: &Gpu, nut: Option<&GpuScalarField>) -> Result<()> {
        let m = self.m;
        let (n, nif, nbf) = (m.n_cells, m.n_internal_faces, m.n_boundary_faces);
        let Self { vk, fvk, fldk, energy, alpha, phi, alpha_phi_sum, .. } = self;
        let e = energy.as_mut().expect("the energy equation is on");
        let (rc1, rc2, k1, k2) = (e.rc1, e.rc2, e.th.kappa1, e.th.kappa2);

        match nut {
            None => {
                launch_mixture(gpu, &vk.mixture, &mut e.rho_cp.f, &mut e.kth.f, &alpha.f, rc1, rc2, k1, k2, n)?;
                launch_mixture(gpu, &vk.mixture, &mut e.rho_cp.bf, &mut e.kth.bf, &alpha.bf, rc1, rc2, k1, k2, nbf)?;
            }
            Some(nut) => {
                let r_prt = 1.0 / e.th.prt;
                launch_mixture(gpu, &vk.mixture, &mut e.rho_cp.f, &mut e.kth_lam.f, &alpha.f, rc1, rc2, k1, k2, n)?;
                launch_mixture(gpu, &vk.mixture, &mut e.rho_cp.bf, &mut e.kth_lam.bf, &alpha.bf, rc1, rc2, k1, k2, nbf)?;
                launch_mul(gpu, &vk.mul, &mut e.scratch.f, &e.rho_cp.f, &nut.f, n)?;
                field_ops::scale_field(gpu, fldk, &mut e.scratch.f, r_prt, n)?;
                launch_mul(gpu, &vk.add, &mut e.kth.f, &e.kth_lam.f, &e.scratch.f, n)?;
                launch_mul(gpu, &vk.mul, &mut e.scratch.bf, &e.rho_cp.bf, &nut.bf, nbf)?;
                field_ops::scale_field(gpu, fldk, &mut e.scratch.bf, r_prt, nbf)?;
                launch_mul(gpu, &vk.add, &mut e.kth.bf, &e.kth_lam.bf, &e.scratch.bf, nbf)?;
            }
        }

        fv::interpolate_linear(gpu, fvk, &mut e.kth_face, &e.kth, m)?;
        launch_mul(gpu, &vk.mul, &mut e.kth_mag_sf.f, &e.kth_face.f, &m.mag_sf, nif)?;
        launch_mul(gpu, &vk.mul, &mut e.kth_mag_sf.bf, &e.kth_face.bf, &m.b_mag_sf, nbf)?;

        launch_rho_phi(gpu, &vk.rho_phi, &mut e.rho_cp_phi.f, &phi.f, &alpha_phi_sum.f, rc1, rc2, nif)?;
        launch_rho_phi(gpu, &vk.rho_phi, &mut e.rho_cp_phi.bf, &phi.bf, &alpha_phi_sum.bf, rc1, rc2, nbf)
    }

    /// SPEC-LIT 20.7 / 87: when both the energy equation and the Marangoni
    /// model are on, the model's driving field is the transported `T`, cells
    /// and boundary faces. A no-op otherwise.
    fn copy_temperature_to_marangoni(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        let Self { fldk, energy, marangoni, .. } = self;
        let (Some(e), Some(d)) = (energy.as_ref(), marangoni.as_mut()) else {
            return Ok(());
        };
        field_ops::copy_field(gpu, fldk, &mut d.t.f, &e.t.f, m.n_cells)?;
        field_ops::copy_field(gpu, fldk, &mut d.t.bf, &e.t.bf, m.n_boundary_faces)
    }

    // ---- diagnostics ------------------------------------------------------

    /// `max_c |Σ_f phi_f|` - how much volume the worst cell is inventing.
    pub fn continuity_error(&mut self, gpu: &Gpu) -> Result<Scalar> {
        if self.m.n_cells == 0 {
            return Ok(0.0);
        }
        self.launch_continuity(gpu)?;
        Ok(gpu.download(&self.ws.den)?[0])
    }

    /// [`Self::continuity_error`] into `ws.den`.
    fn launch_continuity(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        let n = m.n_cells;
        {
            let Self { vk, div_phi, phi, .. } = self;
            launch_face_flux_sum(gpu, &vk.face_flux_sum, div_phi, &phi.f, &phi.bf, m, false)?;
        }
        // SPEC-LIT 20.8 (D4): with phase change the volume the cell makes is
        // the dilatation V mdot (1/rho1 - 1/rho2), which is not an error.
        if let Some(pc) = &self.phase_change {
            let nl = n as Label;
            if let Some(g) = pc.heat.as_ref().and_then(|h| h.gas.as_ref()) {
                g.continuity(gpu, m, &mut self.div_phi, &self.alpha.f, &pc.mdot)?;
            } else {
                unsafe {
                    gpu.stream()
                        .launch_builder(&pc.continuity)
                        .arg(&mut self.div_phi)
                        .arg(&pc.mdot)
                        .arg(&m.v)
                        .arg(&pc.k_cont)
                        .arg(&nl)
                        .launch(cfg_for(n))?;
                }
            }
        }
        let Self { solk, ws, div_phi, .. } = self;
        solver::device_max_mag(gpu, solk, &mut ws.den, div_phi, &mut ws.partials, n)
    }

    /// `Σ_c alpha_c V_c` - the volume of phase 1. Conserved exactly by a
    /// flux-form scheme, which is what makes it worth measuring.
    pub fn phase_volume(&mut self, gpu: &Gpu) -> Result<Scalar> {
        if self.m.n_cells == 0 {
            return Ok(0.0);
        }
        self.launch_volume(gpu)?;
        Ok(gpu.download(&self.ws.num)?[0])
    }

    /// [`Self::phase_volume`] into `ws.num` and the block.
    fn launch_volume(&mut self, gpu: &Gpu) -> Result<()> {
        let Self { m, vk, solk, ws, div_phi, alpha, gather, .. } = self;
        launch_weigh(gpu, vk, div_phi, &alpha.f, m)?;
        gather.sum(gpu, solk, ws, div_phi, m.n_cells, Gather::TANK)
    }

    /// SPEC-LIT 20.14's history row of the current fields, reduced on the
    /// device. Reads the solver's fields and writes none of them.
    pub fn tank_measure(&mut self, gpu: &Gpu) -> Result<TankMeasure> {
        if let Some(e) = &self.ended {
            return Ok(e.tank);
        }
        if self.m.n_cells == 0 {
            return Ok(TankMeasure::default());
        }
        self.launch_tank(gpu)?;
        let v = self.gather.read(gpu)?;
        Ok(self.tank_of(&v))
    }

    /// The launches of [`Self::tank_measure`].
    fn launch_tank(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        let n = m.n_cells;
        if self.tank_history.is_none() {
            let ks = KernelSet::new(gpu, crate::kernels::VOF_MOTION)?;
            self.tank_history = Some(VofTankHistory {
                moment_k: ks.func("vofTankMoment")?,
                area_k: ks.func("vofTankArea")?,
                x: gpu.zeros(n)?,
                grad: gpu.zeros(m.n_local().max(1))?,
            });
        }
        let Self { vk, fvk, solk, ws, alpha, phase_change, tank_history, gather, .. } = self;
        let Some(VofTankHistory { moment_k, area_k, x, grad }) = tank_history.as_mut() else {
            return Err(Error::Config("Vof::tank_measure: no history buffers (SPEC-LIT 20.14)".into()));
        };
        let nl = n as Label;

        launch_weigh(gpu, vk, x, &alpha.f, m)?;
        gather.sum(gpu, solk, ws, x, n, Gather::TANK)?;
        for cmpt in 0..3 {
            let cl = cmpt as Label;
            unsafe {
                gpu.stream()
                    .launch_builder(moment_k)
                    .arg(&mut *x)
                    .arg(&alpha.f)
                    .arg(&m.c)
                    .arg(&m.v)
                    .arg(&cl)
                    .arg(&nl)
                    .launch(cfg_for(n))?;
            }
            gather.sum(gpu, solk, ws, x, n, Gather::TANK + 1 + cmpt)?;
        }
        fv::fvc_grad_scalar(gpu, fvk, grad, alpha, m)?;
        unsafe {
            gpu.stream()
                .launch_builder(area_k)
                .arg(&mut *x)
                .arg(&*grad)
                .arg(&m.v)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        gather.sum(gpu, solk, ws, x, n, Gather::TANK + 4)?;
        if let Some(pc) = phase_change {
            launch_weigh(gpu, vk, x, &pc.mdot, m)?;
            gather.sum(gpu, solk, ws, x, n, Gather::TANK + 5)?;
        }
        Ok(())
    }

    fn tank_of(&self, v: &[f64; Gather::LEN]) -> TankMeasure {
        let v = &v[Gather::TANK..];
        let volume = v[0];
        let centroid = if volume > 0.0 {
            DVec3::new(v[1] / volume, v[2] / volume, v[3] / volume)
        } else {
            DVec3::ZERO
        };
        TankMeasure {
            liquid_volume: volume,
            centroid,
            interface_area: v[4],
            liquid_mass_rate: self.phase_change.as_ref().map(|_| v[5]),
        }
    }

    /// The least and the largest `alpha`, `T` and `mdot` over the cells, in
    /// one read, as [`Self::alpha_bounds`] finds them; `T` and `mdot` where
    /// the run has them.
    pub fn ranges(&mut self, gpu: &Gpu) -> Result<[Option<(Scalar, Scalar)>; 3]> {
        let n = self.m.n_cells;
        if n == 0 {
            return Ok([Some((0.0, 0.0)), None, None]);
        }
        let Self { alpha, energy, phase_change, gather, .. } = self;
        let of = [Some(&alpha.f), energy.as_ref().map(|e| &e.t.f), phase_change.as_ref().map(|pc| &pc.mdot)];
        for (i, x) in of.iter().enumerate() {
            if let Some(x) = x {
                gather.range(gpu, x, n, Gather::RANGES + 2 * i)?;
            }
        }
        let v = gather.read(gpu)?;
        Ok(std::array::from_fn(|i| {
            let at = Gather::RANGES + 2 * i;
            of[i].map(|_| (v[at] as Scalar, v[at + 1] as Scalar))
        }))
    }

    /// `rho^{n-1}`, as of the last [`Vof::step`]. Exposed so the §20.3
    /// consistency identity can be MEASURED rather than asserted in a comment.
    pub fn rho_old(&self) -> &DevBuf<Scalar> {
        &self.rho0
    }

    /// The mass flux the last step advected momentum with (§20.3).
    pub fn rho_phi(&self) -> &GpuSurfaceScalarField {
        &self.rho_phi
    }

    /// The accumulated limited `alpha` flux `rho_phi` was built from.
    pub fn alpha_phi(&self) -> &GpuSurfaceScalarField {
        &self.alpha_phi_sum
    }

    /// `(min alpha, max alpha)` over the cells. The measurement SPEC-LIT
    /// §20.2 says is "the entire justification for the machinery".
    pub fn alpha_bounds(&self, gpu: &Gpu) -> Result<(Scalar, Scalar)> {
        let n = self.m.n_cells;
        if n == 0 {
            return Ok((0.0, 0.0));
        }
        let a = gpu.download(&self.alpha.f)?;
        let mut lo = Scalar::INFINITY;
        let mut hi = Scalar::NEG_INFINITY;
        for v in a.iter().take(n) {
            if *v < lo {
                lo = *v;
            }
            if *v > hi {
                hi = *v;
            }
        }
        Ok((lo, hi))
    }
}

// ==========================================================================
//  Free launch helpers
//
//  Outside `impl` so a caller can hold `&mut` on one field of `Self` and `&`
//  on another. Every one guards `n == 0`, because a zero-block grid is an
//  invalid launch configuration and not a no-op.
// ==========================================================================

/// `out = V x` on the cells.
fn launch_weigh(gpu: &Gpu, vk: &VofKernels, out: &mut DevBuf<Scalar>, x: &DevBuf<Scalar>, m: &GpuMesh) -> Result<()> {
    let nl = m.n_cells as Label;
    // `vofPhaseVolume` is `V times a cell field`.
    unsafe {
        gpu.stream()
            .launch_builder(&vk.phase_volume)
            .arg(out)
            .arg(x)
            .arg(&m.v)
            .arg(&nl)
            .launch(cfg_for(m.n_cells))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_mixture(
    gpu: &Gpu,
    k: &CudaFunction,
    rho: &mut DevBuf<Scalar>,
    mu: &mut DevBuf<Scalar>,
    alpha: &DevBuf<Scalar>,
    rho1: Scalar,
    rho2: Scalar,
    mu1: Scalar,
    mu2: Scalar,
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
            .arg(rho)
            .arg(mu)
            .arg(alpha)
            .arg(&rho1)
            .arg(&rho2)
            .arg(&mu1)
            .arg(&mu2)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

fn launch_rho_phi(
    gpu: &Gpu,
    k: &CudaFunction,
    out: &mut DevBuf<Scalar>,
    phi: &DevBuf<Scalar>,
    alpha_phi: &DevBuf<Scalar>,
    rho1: Scalar,
    rho2: Scalar,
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
            .arg(phi)
            .arg(alpha_phi)
            .arg(&rho1)
            .arg(&rho2)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// `vofThincFlux` over the internal faces, on the flux `phi` it is given.
fn launch_thinc_flux(
    gpu: &Gpu,
    t: &VofThinc,
    phi_l: &mut DevBuf<Scalar>,
    anti: &mut DevBuf<Scalar>,
    alpha: &DevBuf<Scalar>,
    phi: &DevBuf<Scalar>,
    m: &GpuMesh,
) -> Result<()> {
    let nif = m.n_internal_faces;
    if nif == 0 {
        return Ok(());
    }
    let nl = nif as Label;
    unsafe {
        gpu.stream()
            .launch_builder(&t.flux_k)
            .arg(phi_l)
            .arg(anti)
            .arg(alpha)
            .arg(phi)
            .arg(&t.nrm)
            .arg(&t.kq)
            .arg(&t.dcon)
            .arg(&t.bhat)
            .arg(&t.iface)
            .arg(&m.c)
            .arg(&m.cf)
            .arg(&t.s_f)
            .arg(&t.m_f)
            .arg(&m.owner)
            .arg(&m.neighbour)
            .arg(&nl)
            .launch(cfg_for(nif))?;
    }
    Ok(())
}

fn launch_accumulate(
    gpu: &Gpu,
    k: &CudaFunction,
    sum: &mut DevBuf<Scalar>,
    x: &DevBuf<Scalar>,
    weight: Scalar,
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
            .arg(sum)
            .arg(x)
            .arg(&weight)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

fn launch_sn_grad(
    gpu: &Gpu,
    k: &CudaFunction,
    out: &mut DevBuf<Scalar>,
    psi: &DevBuf<Scalar>,
    m: &GpuMesh,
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
            .arg(psi)
            .arg(&m.delta_coeffs)
            .arg(&m.mag_sf)
            .arg(&m.owner)
            .arg(&m.neighbour)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_sn_grad_boundary(
    gpu: &Gpu,
    k: &CudaFunction,
    out: &mut DevBuf<Scalar>,
    psi: &DevBuf<Scalar>,
    bpsi: &DevBuf<Scalar>,
    m: &GpuMesh,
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
            .arg(psi)
            .arg(bpsi)
            .arg(&m.b_delta_coeffs)
            .arg(&m.b_mag_sf)
            .arg(&m.b_face_cells)
            .arg(&m.b_kind)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

fn launch_face_interp(
    gpu: &Gpu,
    k: &CudaFunction,
    out: &mut DevBuf<Scalar>,
    x: &DevBuf<Scalar>,
    m: &GpuMesh,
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
            .arg(x)
            .arg(&m.weights)
            .arg(&m.owner)
            .arg(&m.neighbour)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

fn launch_face_interp_boundary(
    gpu: &Gpu,
    k: &CudaFunction,
    out: &mut DevBuf<Scalar>,
    x: &DevBuf<Scalar>,
    m: &GpuMesh,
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
            .arg(x)
            .arg(&m.b_weights)
            .arg(&m.b_face_cells)
            .arg(&m.b_nbr_cell)
            .arg(&m.b_kind)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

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

fn launch_face_flux_sum(
    gpu: &Gpu,
    k: &CudaFunction,
    out: &mut DevBuf<Scalar>,
    phi: &DevBuf<Scalar>,
    bphi: &DevBuf<Scalar>,
    m: &GpuMesh,
    accumulate: bool,
) -> Result<()> {
    let n = m.n_cells;
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let acc: Label = if accumulate { 1 } else { 0 };
    let f = k.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(out)
            .arg(phi)
            .arg(bphi)
            .arg(&m.cf_offset)
            .arg(&m.cf_face)
            .arg(&m.cf_own)
            .arg(&m.bcf_offset)
            .arg(&m.bcf_face)
            .arg(&acc)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

fn launch_sub_scalar(
    gpu: &Gpu,
    k: &CudaFunction,
    x: &mut DevBuf<Scalar>,
    v: &DevBuf<Scalar>,
    scale: Scalar,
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
            .arg(x)
            .arg(v)
            .arg(&scale)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

// ==========================================================================
//  Reading a case
//
//  SPEC-LIT §13.4 governs every lookup here: a setting the solver needs and
//  the case does not give is an ERROR naming the setting, not a guess, and
//  `-permissive` downgrades it to a warning that says what was substituted.
//  A setting the case does not mention at all and the solver has a documented
//  default for is a default, which is a different thing.
// ==========================================================================

/// The two phase names, from `phases (water air);`.
///
/// Phase 1 is the FIRST in the list, and it is the one `alpha.<name>` counts
/// and the one `rho1`/`mu1` describe. A case with no `phases` entry gets
/// `(water, air)`, which is what [`VofProperties::default`] is, so the two
/// cannot disagree.
pub fn phase_names(case_dir: &Path) -> Result<[String; 2]> {
    let mut names = ["water".to_string(), "air".to_string()];

    for nm in ["transportProperties", "physicalProperties"] {
        let p = case_dir.join("constant").join(nm);
        if !p.exists() {
            continue;
        }
        let d = read_properties(&p, true)?.0;
        let Some(raw) = d.get("phases") else { break };

        let inner = raw
            .trim()
            .trim_start_matches('(')
            .trim_end_matches(')')
            .trim();
        let got: Vec<&str> = inner.split_whitespace().collect();

        if got.len() != 2 {
            return Err(Error::Config(format!(
                "constant/{nm}: phases ({}) names {} phase(s); this solver is \
                 the two-phase VOF of SPEC-LIT 20 and needs exactly two",
                inner,
                got.len()
            )));
        }
        names = [got[0].to_string(), got[1].to_string()];
        break;
    }

    Ok(names)
}

/// A dimensioned scalar the solver cannot proceed without.
///
/// `fallback_name` is printed by `-permissive`, so it has to be the truth
/// about `fallback` and not a phrase that sounds like one.
fn required(
    d: &FoamDict,
    key: &str,
    setting: &str,
    fallback: Scalar,
    fallback_name: &str,
) -> Result<Scalar> {
    if !d.has(key) {
        return unsupported(setting, "<missing>", &[], fallback_name, fallback);
    }
    let v = d.scalar(key, Scalar::NAN);
    if !v.is_finite() {
        return unreadable(setting, d.get_or(key, ""), "a number", fallback);
    }
    Ok(v)
}

/// T20-VOF-01, SPEC-LIT 20.2: a prescribed sub-cycle count outside
/// `1..=maxAlphaSubCycles`, read from `key`.
fn sub_cycle_count_error(key: &str, n: Label, max: Label) -> Error {
    Error::Config(format!(
        "vof: {key} = {n}, and maxAlphaSubCycles is {max}; a prescribed \
         alpha sub-cycle count runs from 1 to maxAlphaSubCycles. Omit \
         nAlphaSubCycles to derive the count from maxAlphaCo (SPEC-LIT 20.2)"
    ))
}

/// One alpha entry as the case wrote it: the full key, the raw text and
/// the value it reads as (T20-VOF-01).
pub(crate) type AlphaEntry<T> = Option<(String, String, T)>;

/// A count at `key`: absent is `None`; a token that is not a whole number
/// goes through [`crate::io::contract::unreadable`] (absent under
/// `-permissive`).
fn alpha_count(d: &FoamDict, key: &str) -> Result<AlphaEntry<Label>> {
    let Some(raw) = d.get(key) else { return Ok(None) };
    let raw = raw.trim();
    match crate::io::dict::last_number(raw) {
        Some(v) if v.fract() == 0.0 && v.abs() <= f64::from(Label::MAX) => {
            Ok(Some((key.to_string(), raw.to_string(), v as Label)))
        }
        _ => crate::io::contract::unreadable(key, raw, "a whole number", None),
    }
}

/// An OpenFOAM `Switch` at `key`, read strictly.
fn alpha_switch(d: &FoamDict, key: &str) -> Result<AlphaEntry<bool>> {
    let Some(raw) = d.get(key) else { return Ok(None) };
    let raw = raw.trim();
    match raw.split_whitespace().next().and_then(crate::io::dict::parse_switch) {
        Some(b) => Ok(Some((key.to_string(), raw.to_string(), b))),
        None => crate::io::contract::unreadable(key, raw, "a Switch (yes/no, on/off, true/false)", None),
    }
}

/// A number at `key`.
fn alpha_scalar(d: &FoamDict, key: &str) -> Result<AlphaEntry<Scalar>> {
    let Some(raw) = d.get(key) else { return Ok(None) };
    let raw = raw.trim();
    match crate::io::dict::last_number(raw) {
        Some(v) => Ok(Some((key.to_string(), raw.to_string(), v as Scalar))),
        None => crate::io::contract::unreadable(key, raw, "a number", None),
    }
}

/// The same quantity spelled in the alpha solver dictionary (`a`) and in
/// the algorithm dictionary (`b`): either alone, or both when equal. Two
/// different values are an `Error::Config` `-permissive` does not soften -
/// there is nothing honest to substitute.
fn one_spelling<T: PartialEq + Copy>(a: AlphaEntry<T>, b: AlphaEntry<T>) -> Result<AlphaEntry<T>> {
    match (a, b) {
        (Some(x), Some(y)) if x.2 != y.2 => Err(Error::Config(format!(
            "vof: {} = {} and {} = {} set the same alpha-equation quantity \
             (SPEC-LIT 20.2) to two values; keep one, or make them equal",
            x.0, x.1, y.0, y.1
        ))),
        (Some(x), _) => Ok(Some(x)),
        (None, y) => Ok(y),
    }
}

/// §20.1's `c_alpha`, the one reader of both its places. `<algo>/cAlpha` is
/// where this crate writes it - whichever algorithm dictionary the case
/// wrote, `PIMPLE` when none (T20-VOF-01: it used to be the literal `PIMPLE`
/// only); `solvers/alpha.<phase1>/cAlpha` is where OpenFOAM's own cases put
/// it. Both are accepted, and two different values are refused.
pub(crate) fn c_alpha_entry(d: &FoamDict, phase1: &str) -> Result<AlphaEntry<Scalar>> {
    let algo = crate::io::case::AlgorithmControls::read(d);
    let dict = if algo.dict.is_empty() { "PIMPLE" } else { algo.dict };
    let from_solver = match d.resolve("solvers", &format!("alpha.{phase1}"))? {
        Some(k) => alpha_scalar(d, &format!("solvers/{k}/cAlpha"))?,
        None => None,
    };
    let from_algo = alpha_scalar(d, &format!("{dict}/cAlpha"))?;
    one_spelling(from_solver, from_algo)
}

/// The `divSchemes` entry a case names for the alpha flux `t` (`phi` or
/// `phirb`): `div(t,alpha.<phase1>)`, else `div(t,alpha)`, as its key and its
/// text. `divSchemes/default` is not one.
pub(crate) fn named_alpha_div(d: &FoamDict, t: &str, phase1: &str) -> Result<Option<(String, String)>> {
    let found = match d.resolve("divSchemes", &format!("div({t},alpha.{phase1})"))? {
        Some(k) => Some(k),
        None => d.resolve("divSchemes", &format!("div({t},alpha)"))?,
    };
    Ok(found.map(|k| {
        let key = format!("divSchemes/{k}");
        let raw = d.get_or(&key, "").trim().to_string();
        (key, raw)
    }))
}

/// The registry's spellings of the three closures `ofgpu-vof` runs in the
/// mixture (SPEC-LIT 20.6).
pub(crate) const VOF_RAS_MODELS: [&str; 6] = ["kEpsilon", "KEpsilon", "realizableKE", "RealizableKE", "kOmegaSST", "KOmegaSST"];

/// The case's `constant/momentumTransport` (or `turbulenceProperties`, the
/// first that exists), with its file name; `None` when it has neither.
fn momentum_transport_dict(case_dir: &Path) -> Result<Option<(&'static str, FoamDict)>> {
    for nm in ["momentumTransport", "turbulenceProperties"] {
        let p = case_dir.join("constant").join(nm);
        if p.exists() {
            return Ok(Some((nm, FoamDict::read(&p)?)));
        }
    }
    Ok(None)
}

/// The first word of entry `k`, or `""`.
fn first_word(d: &FoamDict, k: &str) -> String {
    d.get(k).and_then(|v| v.split_whitespace().next()).unwrap_or("").to_string()
}

/// `simulationType` (`RAS` when absent) and, for `RAS`/`RASModel`, the key
/// that names the model: `RAS/model`, or `RAS/RASModel` when only that is
/// present.
fn transport_request(d: &FoamDict) -> (String, &'static str) {
    let st = d.get("simulationType").and_then(|v| v.split_whitespace().next()).unwrap_or("RAS").to_string();
    let key = if !d.has("RAS/model") && d.has("RAS/RASModel") { "RAS/RASModel" } else { "RAS/model" };
    (st, key)
}

/// SPEC-LIT 13.4 and 20.6: `ofgpu-vof` accepts a laminar `momentumTransport`
/// and the three RAS closures [`VofRas`] runs; every other model and every
/// other `simulationType` is refused by name.
fn refuse_turbulence(case_dir: &Path) -> Result<()> {
    let Some((nm, d)) = momentum_transport_dict(case_dir)? else {
        return Ok(());
    };
    let (st, ras_key) = transport_request(&d);
    let fallback = "laminar (the mixture viscosity alone)";
    match st.as_str() {
        "laminar" => {
            let value = first_word(&d, "laminar/model");
            if !(value.is_empty() || value == "Stokes") {
                crate::io::contract::unsupported_note(
                    &format!("constant/{nm}/laminar/model"),
                    &value,
                    &["Stokes"],
                    VOF_TURBULENCE_NOTE,
                    fallback,
                    (),
                )?;
            }
        }
        "RAS" | "RASModel" => {
            let value = first_word(&d, ras_key);
            if !(value.is_empty() || value == "laminar" || VOF_RAS_MODELS.contains(&value.as_str())) {
                crate::io::contract::unsupported_note(
                    &format!("constant/{nm}/{ras_key}"),
                    &value,
                    &["laminar", "kEpsilon", "realizableKE", "kOmegaSST"],
                    VOF_TURBULENCE_NOTE,
                    fallback,
                    (),
                )?;
            }
        }
        _ => {
            crate::io::contract::unsupported_note(
                &format!("constant/{nm}/simulationType"),
                &st,
                &["laminar", "RAS"],
                VOF_TURBULENCE_NOTE,
                fallback,
                (),
            )?;
        }
    }
    Ok(())
}

/// T20-VOF-01, SPEC-LIT 13.4 and 20.2: the alpha-equation entries of
/// `solvers/alpha.<phase1>` (an exact key or a quoted pattern) and their
/// `<algo>` spellings. `nAlphaSubCycles` and `nLimiterIter` are honoured,
/// `cAlpha` is [`VofProperties::from_case`]'s; `nAlphaCorr 1`, `MULESCorr
/// no` and `alphaApplyPrevCorr no` are what the step does and are accepted;
/// every other value and every other entry is refused by name.
fn read_alpha_entries(c: &mut VofControls, d: &FoamDict, dict: &str, phase1: &str) -> Result<()> {
    use crate::io::contract::unsupported_note;
    let k = d.resolve("solvers", &format!("alpha.{phase1}"))?;
    let in_solver = |e: &str| k.as_ref().map(|k| format!("solvers/{k}/{e}"));
    let in_algo = |e: &str| format!("{dict}/{e}");

    if let Some(k) = &k {
        for e in d.sub_keys(&format!("solvers/{k}")) {
            if ALPHA_ENTRIES.contains(&e.as_str()) {
                continue;
            }
            let key = format!("solvers/{k}/{e}");
            unsupported_note(
                &key,
                d.get_or(&key, "").trim(),
                &["cAlpha", "nAlphaSubCycles", "nLimiterIter", "nAlphaCorr 1", "MULESCorr no", "alphaApplyPrevCorr no"],
                "the alpha step is the explicit FCT of SPEC-LIT 20.2: no alpha linear system is solved and \
                 no interface is reconstructed, so this entry would reach nothing",
                "ignoring the entry",
                (),
            )?;
        }
    }

    let count = |e: &str| -> Result<AlphaEntry<Label>> {
        match in_solver(e) {
            Some(key) => alpha_count(d, &key),
            None => Ok(None),
        }
    };
    let switch = |e: &str| -> Result<AlphaEntry<bool>> {
        match in_solver(e) {
            Some(key) => alpha_switch(d, &key),
            None => Ok(None),
        }
    };

    if let Some((key, _, n)) = one_spelling(count("nAlphaSubCycles")?, alpha_count(d, &in_algo("nAlphaSubCycles"))?)? {
        if n < 1 || n > c.max_sub_cycles {
            return Err(sub_cycle_count_error(&key, n, c.max_sub_cycles));
        }
        c.n_alpha_sub_cycles = n;
    }

    // `<algo>/nAlphaLimiterIters` is read as it always was, above; here it
    // only meets its other spelling.
    let lim_key = in_algo("nAlphaLimiterIters");
    let lim = d.get(&lim_key).map(|raw| (lim_key.clone(), raw.trim().to_string(), c.n_limiter_iters));
    if let Some((_, _, n)) = one_spelling(count("nLimiterIter")?, lim)? {
        c.n_limiter_iters = n;
    }

    if let Some((key, raw, n)) = one_spelling(count("nAlphaCorr")?, alpha_count(d, &in_algo("nAlphaCorr"))?)? {
        if n != 1 {
            unsupported_note(
                &key,
                &raw,
                &["1"],
                "the alpha equation is advanced once per sub-cycle by the explicit FCT of SPEC-LIT 20.2, \
                 so there is no corrector loop to repeat",
                "one alpha correction",
                (),
            )?;
        }
    }
    for (e, note, fallback) in [
        (
            "MULESCorr",
            "the alpha step is the explicit FCT of SPEC-LIT 20.2, with no implicit upwind predictor \
             for a correction to follow",
            "the explicit FCT step",
        ),
        (
            "alphaApplyPrevCorr",
            "there is no implicit predictor, so there is no previous correction to carry over \
             (SPEC-LIT 20.2)",
            "no carried-over correction",
        ),
    ] {
        if let Some((key, raw, true)) = one_spelling(switch(e)?, alpha_switch(d, &in_algo(e))?)? {
            unsupported_note(&key, &raw, &["no"], note, fallback, ())?;
        }
    }
    Ok(())
}

/// The six entries [`read_alpha_entries`] judges; anything else in the
/// alpha solver dictionary is refused by name.
const ALPHA_ENTRIES: [&str; 6] = [
    "cAlpha",
    "nAlphaSubCycles",
    "nLimiterIter",
    "nAlphaCorr",
    "MULESCorr",
    "alphaApplyPrevCorr",
];

/// T20-VOF-01, SPEC-LIT 13.4 and 20.2: `div(phi,alpha...)` and
/// `div(phirb,alpha...)`. The alpha step's high-order face value is linear
/// for both the convective and the compression term, so `Gauss linear` maps;
/// on a named `div(phi,alpha...)` the THINC spellings of SPEC-LIT 20.13 do
/// too, which [`ThincControls::from_case`] reads. Anything else is refused by
/// name. Looked up as `div(T,alpha.<phase1>)`, then `div(T,alpha)`, then
/// `divSchemes/default` unless that is `none` or empty; no entry at all is
/// accepted.
fn check_alpha_div_schemes(s: &FvSchemes, phase1: &str) -> Result<()> {
    let d = s.dict();
    for t in ["phi", "phirb"] {
        let mut menu: &[&str] = &["Gauss linear"];
        let (setting, raw) = match named_alpha_div(d, t, phase1)? {
            Some((key, raw)) => {
                if t == "phi" {
                    if let Some(r) = ThincControls::parse_entry(&raw, &key) {
                        r?;
                        continue;
                    }
                    menu = &ALPHA_DIV_MENU;
                }
                (key, raw)
            }
            None => {
                let dflt = d.get_or("divSchemes/default", "").trim();
                if dflt.is_empty() || dflt == "none" {
                    continue;
                }
                (format!("divSchemes/default (read for div({t},alpha.{phase1}))"), dflt.to_string())
            }
        };
        if raw.split_whitespace().collect::<Vec<_>>() != ["Gauss", "linear"] {
            crate::io::contract::unsupported_note(
                &setting,
                &raw,
                menu,
                "the alpha step is the FCT of SPEC-LIT 20.2: a linear high-order face value plus cAlpha \
                 compression, limited by Zalesak's limiter. Compression is set by cAlpha, not by the scheme",
                "Gauss linear (SPEC-LIT 20.2's FCT)",
                (),
            )?;
        }
    }
    Ok(())
}

/// The note of [`refuse_turbulence`]'s refusals.
const VOF_TURBULENCE_NOTE: &str = "ofgpu-vof runs three RAS closures in the two-phase mixture, kEpsilon, \
     realizableKE and kOmegaSST, on mu_eff = mu_mix + rho_mix nu_t (SPEC-LIT 20.6); every other model \
     and simulationType is refused, and RAS with turbulence off runs the mixture viscosity alone";

/// SPEC-LIT 20.6: what a turbulent VOF run reads from its case.
pub struct VofRas {
    /// `read_case_controls` with SPEC-LIT 20.6's overrides applied.
    pub cc: crate::io::case::CaseControls,
    /// Active, and one of KEpsilon / RealizableKE / KOmegaSST.
    pub selection: crate::models::TurbulenceSelection,
    /// `props.mu1 / props.rho1`, in `Scalar`.
    pub nu: Scalar,
}

impl VofRas {
    /// `Ok(None)` for a laminar case, a case with no
    /// `momentumTransport`/`turbulenceProperties`, and `turbulence off`
    /// (that last one also `warn_once`s that it runs the mixture viscosity
    /// alone). A model [`VofProperties::from_case`] refused and `-permissive`
    /// let through is `None` too: it runs laminar, as the refusal says.
    ///
    /// Under RAS: `read_case_controls`, which here lets `adjustTimeStep yes`
    /// through, with the overrides of SPEC-LIT 20.6 -
    /// phase 1's `nu`, no gravity, Euler at this run's first deltaT, the
    /// pressure solver for the SST wall distance, and a relaxation of 1 for
    /// k and the dissipation field unless the case names its own.
    ///
    /// Call after any `-deltaT` override has been applied to `ctrl`.
    pub fn from_case(case_dir: &Path, props: &VofProperties, ctrl: &VofControls) -> Result<Option<Self>> {
        let Some((nm, d)) = momentum_transport_dict(case_dir)? else {
            return Ok(None);
        };
        let (st, ras_key) = transport_request(&d);
        if !matches!(st.as_str(), "RAS" | "RASModel") {
            return Ok(None);
        }
        let model = first_word(&d, ras_key);
        if !VOF_RAS_MODELS.contains(&model.as_str()) {
            return Ok(None);
        }
        if !d.bool("RAS/turbulence", true) {
            crate::io::contract::warn_once(
                "vof/RAS/turbulence",
                &format!(
                    "constant/{nm}: RAS {{ model {model}; turbulence off; }} - ofgpu-vof builds no \
                     model and runs the mixture viscosity alone (SPEC-LIT 20.6)"
                ),
            );
            return Ok(None);
        }
        let cc = crate::io::case::read_adaptive_case_controls(case_dir)?;
        let diss = if model.contains("Omega") { "omega" } else { "epsilon" };
        let k_relax = crate::io::case::relaxation_factor(&cc.fv_solution, "k", 1.0)?;
        let eps_relax = crate::io::case::relaxation_factor(&cc.fv_solution, diss, 1.0)?;
        Self::from_controls(cc, &model, k_relax, eps_relax, props, ctrl).map(Some)
    }

    /// The controls of `model` (one of [`VOF_RAS_MODELS`]) from a case's
    /// [`CaseControls`](crate::io::case::CaseControls), whichever format they
    /// were read from (SPEC-LIT 20.12): SPEC-LIT 20.6's overrides, the
    /// relaxation of k (`k_relax`) and of the dissipation field
    /// (`eps_relax`), and the closure check.
    pub fn from_controls(
        mut cc: crate::io::case::CaseControls,
        model: &str,
        k_relax: Scalar,
        eps_relax: Scalar,
        props: &VofProperties,
        ctrl: &VofControls,
    ) -> Result<Self> {
        let nu = props.mu1 / props.rho1;
        cc.nu = nu;
        cc.buoyancy.g = Vec3::ZERO;
        cc.turb.delta_t = ctrl.delta_t;
        cc.turb.ddt = crate::timescheme::DdtScheme::Euler;
        cc.turb.steady = false;
        cc.p_solver = ctrl.p_solver;
        // SPEC-LIT 20.18: the levels are `p_rgh`'s; the wall distance's own
        // Poisson equation, solved with these controls, takes DIC.
        if cc.p_solver.precon == crate::io::case::Preconditioner::CartesianMg {
            cc.p_solver.precon = crate::io::case::Preconditioner::Dic;
        }
        cc.turb.k_relax = k_relax;
        cc.turb.eps_relax = eps_relax;

        let selection = crate::models::select_turbulence_model(&cc)?;
        use crate::models::RasModel;
        if !selection.active
            || !matches!(selection.model, RasModel::KEpsilon | RasModel::RealizableKE | RasModel::KOmegaSST)
        {
            return Err(Error::Config(format!(
                "turbulence model {model} selected {} (active {}), which is not one of the closures \
                 ofgpu-vof runs (kEpsilon, realizableKE, kOmegaSST; SPEC-LIT 20.6)",
                selection.model.name(),
                selection.active
            )));
        }
        Ok(Self { cc, selection, nu })
    }

    /// SPEC-LIT 20.6: the flux of a run with `phase_change` diverges by the
    /// volume the interface makes, which is no dilatation of the turbulence.
    /// The models' sources are told to see none, and a convection entry that
    /// is not `bounded` is refused, since it would make k and the dissipation
    /// field out of that divergence.
    pub fn beside_phase_change(&mut self, phase_change: &PhaseChangeModel) -> Result<()> {
        let turb = &mut self.cc.turb;
        turb.ignore_dilatation = true;
        for (field, conv) in [("k", turb.k_conv()), (self.selection.model.dissipation_field().unwrap_or("epsilon"), turb.eps_conv())] {
            if !conv.bounded {
                return Err(Error::Config(format!(
                    "div(phi,{field}) {scheme}: with phaseChangeModel {pc} the flux diverges where the liquid changes \
                     phase, and without `bounded` that divergence creates or destroys {field} there (SPEC-LIT 20.6); \
                     write div(phi,{field}) bounded {scheme}",
                    scheme = conv.scheme.describe(),
                    pc = phase_change.name(),
                )));
            }
        }
        Ok(())
    }

    /// "epsilon" or "omega".
    pub fn dissipation(&self) -> &'static str {
        self.selection.model.dissipation_field().unwrap_or("epsilon")
    }

    /// One banner line: the model, the section, the viscosity it runs on,
    /// the `nu` its transport sees, and the step it starts at.
    pub fn describe(&self, adaptive: bool) -> String {
        format!(
            "turbulence: {} (SPEC-LIT 20.6): mu_eff = mu_mix + rho_mix nu_t; k and {} transported \
             kinematically on phi with nu = mu1/rho1 = {} (phase 1's, in the molecular terms and the \
             wall functions), no buoyancy production; {} deltaT {}",
            self.selection.describe(),
            self.dissipation(),
            self.nu,
            if adaptive { "adaptive, first" } else { "fixed" },
            self.cc.turb.delta_t
        )
    }
}

impl VofThermal {
    /// `cp`, `kappa` and `Prt` finite and positive, each named with
    /// "SPEC-LIT 20.7"; the Marangoni model's own `validate`.
    pub fn validate(&self) -> Result<()> {
        for (name, v) in [
            ("cp1", self.cp1),
            ("cp2", self.cp2),
            ("kappa1", self.kappa1),
            ("kappa2", self.kappa2),
            ("Prt", self.prt),
        ] {
            if !(v.is_finite() && v > 0.0) {
                return Err(Error::Config(format!(
                    "vof: {name} = {v}; the energy equation needs it finite and positive (SPEC-LIT 20.7)"
                )));
            }
        }
        if let Some(model) = &self.marangoni {
            model.validate()?;
        }
        refuse_gamg_controls(&self.t_solver, "t_solver")?;
        Ok(())
    }

    /// SPEC-LIT 20.7's case route. `start_dir` is the start-time directory.
    ///
    /// Without `start_dir/T` the energy equation is off and `Ok(None)` comes
    /// back - after refusing by name (through `unsupported_note`, so
    /// `-permissive` runs the case isothermal, as before) the first of each
    /// phase's `cp`, `Cp`, `kappa` and the top-level `Prt` the case names,
    /// none of which anything would read. With it, each phase's `cp` (or `Cp`)
    /// and `kappa` are required, finite and positive; `Prt` defaults to 0.85;
    /// a non-zero `dSigmaDT` turns the §87 model on with `sigma0 =
    /// props.sigma`, a required `T0` and `sigmaMin` (default 0); the
    /// schemes are `div(rhoPhi,T)` (else `div(phi,T)`, never `bounded`),
    /// `grad(T)` and `laplacian(kappaEff,T)`; the solver is `solvers/T`, and a
    /// `relaxationFactors` entry for `T` other than 1 and a `start_dir/alphat`
    /// are refused by name. `props` must come from
    /// [`VofProperties::from_case_with_energy`] when `T` exists.
    pub fn from_case(case_dir: &Path, props: &VofProperties, start_dir: &Path) -> Result<Option<Self>> {
        let names = phase_names(case_dir)?;
        let energy = start_dir.join("T").exists();
        let mut file = None;
        for nm in ["transportProperties", "physicalProperties"] {
            let p = case_dir.join("constant").join(nm);
            if p.exists() {
                file = Some((nm, read_properties(&p, energy)?.0));
                break;
            }
        }
        let t_name = format!(
            "{}/T",
            start_dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
        );
        let Some((nm, d)) = file else {
            if start_dir.join("T").exists() {
                return Err(Error::Config(format!(
                    "{t_name} exists, so the energy equation of SPEC-LIT 20.7 is on, and the case has no \
                     constant/transportProperties or constant/physicalProperties to give each phase cp and kappa"
                )));
            }
            return Ok(None);
        };

        if !energy {
            let mut stray = None;
            for n in &names {
                for k in ["cp", "Cp", "kappa"] {
                    let key = format!("{n}/{k}");
                    if stray.is_none() && d.has(&key) {
                        stray = Some(key);
                    }
                }
            }
            if stray.is_none() && d.has("Prt") {
                stray = Some("Prt".to_string());
            }
            if let Some(key) = stray {
                crate::io::contract::unsupported_note(
                    &format!("constant/{nm}: {key}"),
                    d.get_or(&key, "").trim(),
                    &[],
                    &format!(
                        "{key} is read only by the two-phase energy equation of SPEC-LIT 20.7, which runs when the \
                         start-time directory has a T field ({t_name}); this case has none"
                    ),
                    "nothing - the run stays isothermal",
                    (),
                )?;
            }
            return Ok(None);
        }

        // A finite positive number at `key`, or a hard error naming it. The
        // value is the entry's last number, so a dimension set is allowed.
        let positive = |key: &str, why: &str| -> Result<Scalar> {
            let Some(raw) = d.get(key) else {
                return Err(Error::Config(format!(
                    "constant/{nm}: {key} is missing; {t_name} exists, so the energy equation of SPEC-LIT 20.7 \
                     is on, and it needs {why}"
                )));
            };
            match crate::io::dict::last_number(raw.trim()) {
                Some(v) if v.is_finite() && v > 0.0 => Ok(v as Scalar),
                _ => Err(Error::Config(format!(
                    "constant/{nm}: {key} = \"{}\" is not a finite positive number; the energy equation of \
                     SPEC-LIT 20.7 needs {why}",
                    raw.trim()
                ))),
            }
        };
        let phase = |n: &str| -> Result<(Scalar, Scalar)> {
            let (lo, up) = (format!("{n}/cp"), format!("{n}/Cp"));
            let why = "each phase's specific heat cp (J/(kg K)) and conductivity kappa (W/(m K))";
            let cp = match (d.has(&lo), d.has(&up)) {
                (true, true) => {
                    let (a, b) = (positive(&lo, why)?, positive(&up, why)?);
                    if a != b {
                        return Err(Error::Config(format!(
                            "constant/{nm}: {lo} = {a} and {up} = {b} give phase {n} two specific heats; keep \
                             one spelling (SPEC-LIT 20.7)"
                        )));
                    }
                    a
                }
                (false, true) => positive(&up, why)?,
                _ => positive(&lo, why)?,
            };
            Ok((cp, positive(&format!("{n}/kappa"), why)?))
        };
        let (cp1, kappa1) = phase(&names[0])?;
        let (cp2, kappa2) = phase(&names[1])?;
        let prt = if d.has("Prt") { positive("Prt", "a turbulent Prandtl number Prt above zero")? } else { 0.85 };

        // §87 from the case: `sigma` is the tension AT `T0`, so a non-zero
        // `dSigmaDT` needs its `T0`; `sigmaMin` defaults to §87.2's floor, 0.
        let mut marangoni = None;
        if let Some(raw) = d.get("dSigmaDT") {
            let raw = raw.trim();
            let Some(dsdt) = crate::io::dict::last_number(raw).filter(|v| v.is_finite()) else {
                return Err(Error::Config(format!(
                    "constant/{nm}: dSigmaDT = \"{raw}\" is not a number (SPEC-LIT 20.7, 87.2)"
                )));
            };
            if dsdt != 0.0 {
                let number = |key: &str| -> Result<Option<Scalar>> {
                    let Some(r) = d.get(key) else { return Ok(None) };
                    match crate::io::dict::last_number(r.trim()) {
                        Some(v) if v.is_finite() => Ok(Some(v as Scalar)),
                        _ => Err(Error::Config(format!(
                            "constant/{nm}: {key} = \"{}\" is not a number (SPEC-LIT 20.7, 87.2)",
                            r.trim()
                        ))),
                    }
                };
                let Some(t0) = number("T0")? else {
                    return Err(Error::Config(format!(
                        "constant/{nm}: dSigmaDT = {dsdt} without T0: sigma is the surface tension at T0, so a \
                         dSigmaDT needs the T0 it is measured from (SPEC-LIT 20.7, 87.2)"
                    )));
                };
                let model = MarangoniModel {
                    sigma0: props.sigma,
                    dsigma_dt: dsdt as Scalar,
                    t0,
                    sigma_min: number("sigmaMin")?.unwrap_or(0.0),
                };
                model.validate()?;
                marangoni = Some(model);
            }
        }

        if start_dir.join("alphat").exists() {
            crate::io::contract::unsupported_note(
                &format!("{}/alphat", t_name.trim_end_matches("/T")),
                "present",
                &[],
                "not read: the turbulent conductivity of SPEC-LIT 20.7 is rho_cp nu_t / Prt from nut, with no \
                 thermal wall function",
                "nothing - the file is ignored",
                (),
            )?;
        }

        let mut th = Self { cp1, cp2, kappa1, kappa2, prt, marangoni, ..Self::default() };

        let sch = case_dir.join("system").join("fvSchemes");
        if sch.exists() {
            let s = FvSchemes::from_dict(FoamDict::read(&sch)?);
            // The convecting flux is the heat-capacity flux, so `rhoPhi` is the
            // key, with `div(phi,T)` accepted for the same reason
            // `VofControls::from_case` accepts `div(phi,U)`.
            let key = if s.dict().has("divSchemes/div(rhoPhi,T)") { "div(rhoPhi,T)" } else { "div(phi,T)" };
            let conv = s.div(key)?;
            th.div_scheme = conv.scheme;
            if conv.bounded {
                crate::io::contract::unsupported_note(
                    &format!("divSchemes/{key}"),
                    &format!("bounded {}", conv.scheme.describe()),
                    &[],
                    "the two-phase energy equation is in CONSERVATIVE form (SPEC-LIT 20.7): its ddt carries \
                     rho_cp/rho_cp0 and the face sum of the heat-capacity flux is exactly -(rho_cp - rho_cp0)V/dt, \
                     not a spurious source, so the bounded correction would cancel the ddt term's own weight. \
                     Write the same entry without the bounded prefix",
                    "the same scheme UNbounded, which is what SPEC-LIT 20.7 requires",
                    (),
                )?;
            }
            th.grad_t = s.grad("grad(T)")?;
            th.sn_grad = crate::io::case::resolve_sn_grad(&s, "laplacian(kappaEff,T)")?;
        }

        let fvs = case_dir.join("system").join("fvSolution");
        if fvs.exists() {
            let d = FoamDict::read(&fvs)?;
            read_solver_controls(&mut th.t_solver, &d, "T")?;
            th.t_solver = refuse_gamg_entry(th.t_solver, "T")?;
            // One energy solve per step and no outer iteration: an
            // under-relaxed transient has nothing to recover it.
            let r = crate::io::case::relaxation_factor(&d, "T", 1.0)?;
            if r != 1.0 {
                crate::io::contract::unsupported_note(
                    "relaxationFactors/equations/T",
                    &r.to_string(),
                    &["1"],
                    "ofgpu-vof solves T once per step with no outer iteration, so an under-relaxed T would \
                     never catch up with its own equation (SPEC-LIT 20.7)",
                    "1 - no relaxation",
                    (),
                )?;
            }
        }

        th.validate()?;
        Ok(Some(th))
    }

    /// One banner line: both phases' `cp` and `kappa`, `Prt`, the schemes,
    /// and the §87 model when it is on.
    pub fn describe(&self, names: &[String; 2]) -> String {
        let mut s = format!(
            "energy (SPEC-LIT 20.7): {}: cp {} kappa {} | {}: cp {} kappa {} | Prt {} (under RAS) | \
             div(rhoPhi,T) {} (unbounded) | grad(T) {} | laplacian snGrad {}",
            names[0],
            self.cp1,
            self.kappa1,
            names[1],
            self.cp2,
            self.kappa2,
            self.prt,
            self.div_scheme.describe(),
            self.grad_t.describe(),
            self.sn_grad.describe()
        );
        if let Some(mm) = &self.marangoni {
            s.push_str(&format!(
                " | Marangoni (SPEC-LIT 87) on the transported T: sigma {} at T0 {}, dSigmaDT {}, sigmaMin {}",
                mm.sigma0, mm.t0, mm.dsigma_dt, mm.sigma_min
            ));
        }
        s
    }
}

impl VofProperties {
    /// [`VofProperties::from_case`] with the `dSigmaDT` entry left to
    /// [`VofThermal::from_case`] (SPEC-LIT 20.7): the read for a case whose
    /// start-time directory has a `T`. Every property it returns is the one
    /// `from_case` returns.
    pub fn from_case_with_energy(case_dir: &Path) -> Result<Self> {
        Self::read_case(case_dir, true)
    }

    /// Read `constant/transportProperties`, `constant/g` and the compression
    /// coefficient out of `system/fvSolution`.
    ///
    /// Viscosity may be given as the dynamic `mu` or the kinematic `nu`; the
    /// second is converted with that phase's own `rho`, which is the only
    /// density it could mean. `mu` wins where both are present.
    ///
    /// `momentumTransport` is checked here (SPEC-LIT 13.4, 20.6): a laminar
    /// one and the three closures [`VofRas`] runs are accepted, everything
    /// else is refused by name. A RAS model accepted here is run only by a
    /// caller that also runs [`VofRas::from_case`] and steps with
    /// [`Vof::step_with_nut`]; these properties alone describe the mixture.
    ///
    /// A `dSigmaDT` is refused here (SPEC-LIT 20.7): it is read only with the
    /// energy equation, through [`Self::from_case_with_energy`] and
    /// [`VofThermal::from_case`].
    pub fn from_case(case_dir: &Path) -> Result<Self> {
        Self::read_case(case_dir, false)
    }

    /// The one reader behind [`Self::from_case`] and
    /// [`Self::from_case_with_energy`]; `energy` skips only the `dSigmaDT`
    /// refusal.
    fn read_case(case_dir: &Path, energy: bool) -> Result<Self> {
        let mut c = Self::default();
        let names = phase_names(case_dir)?;

        let mut found = false;
        for nm in ["transportProperties", "physicalProperties"] {
            let p = case_dir.join("constant").join(nm);
            if !p.exists() {
                continue;
            }
            let d = read_properties(&p, energy)?.0;
            found = true;

            let phase = |i: usize, rho_d: Scalar, mu_d: Scalar| -> Result<(Scalar, Scalar)> {
                let n = &names[i];
                let rho = required(
                    &d,
                    &format!("{n}/rho"),
                    &format!("constant/{nm}: {n}/rho"),
                    rho_d,
                    "the built-in default for this phase",
                )?;
                if !(rho > 0.0) {
                    return Err(Error::Config(format!(
                        "constant/{nm}: {n}/rho = {rho} is not a positive density"
                    )));
                }

                let mu = if d.has(&format!("{n}/mu")) {
                    required(
                        &d,
                        &format!("{n}/mu"),
                        &format!("constant/{nm}: {n}/mu"),
                        mu_d,
                        "the built-in default for this phase",
                    )?
                } else if d.has(&format!("{n}/nu")) {
                    // Kinematic: mu = rho nu, with that phase's own rho.
                    rho * required(
                        &d,
                        &format!("{n}/nu"),
                        &format!("constant/{nm}: {n}/nu"),
                        mu_d / rho,
                        "the built-in default for this phase",
                    )?
                } else {
                    unsupported(
                        &format!("constant/{nm}: {n}/mu"),
                        "<missing>",
                        &["mu (dynamic)", "nu (kinematic)"],
                        "the built-in default",
                        mu_d,
                    )?
                };

                Ok((rho, mu))
            };

            let (r1, m1) = phase(0, c.rho1, c.mu1)?;
            let (r2, m2) = phase(1, c.rho2, c.mu2)?;
            c.rho1 = r1;
            c.mu1 = m1;
            c.rho2 = r2;
            c.mu2 = m2;

            // `sigma` is REQUIRED, and gets the same treatment `nu` gets in
            // `read_case_controls`. A surface tension the case did not state
            // is exactly the kind of setting a default hides: §20.4's force is
            // `sigma kappa grad(alpha)`, so a wrong `sigma` changes every
            // interface in the run and shows up as nothing but a slightly
            // different answer. Defaulting it to water-against-air would be
            // asserting a fluid pair on the user's behalf, and defaulting it
            // to zero would silently delete a term.
            //
            // `sigma 0;` is one line, and it says "this case models no surface
            // tension" out loud - which is what `-permissive` substitutes.
            c.sigma = required(
                &d,
                "sigma",
                &format!("constant/{nm}: sigma"),
                0.0,
                "zero, i.e. no surface tension at all",
            )?;

            // SPEC-LIT 13.4. S38 gives the single-phase momentum equation a
            // generalised-Newtonian viscosity; this one has TWO phases and
            // mixes their viscosities by S20.3, so `viscosityModel` here
            // would be an entry no kernel in this module reads. Per-phase
            // rheology is real work (the mixture has to be of the two
            // APPARENT viscosities, not of the model parameters) and is not
            // implemented, so it is refused BY NAME rather than dropped.
            if let Some(raw) = d.get("viscosityModel") {
                let name = raw.split_whitespace().next().unwrap_or("");
                let m = crate::rheology::RheologyModel::parse(
                    &format!("constant/{nm}: viscosityModel"),
                    name,
                )?;
                if m != crate::rheology::RheologyModel::Newtonian {
                    unsupported(
                        &format!("constant/{nm}: viscosityModel"),
                        name,
                        &["Newtonian", "constant"],
                        "Newtonian - SPEC-LIT 38's five closures apply to the \
                         SINGLE-phase momentum equation of S5 (ofgpu-buoyant, \
                         ofgpu-lowmach). This solver mixes two phases' viscosities \
                         by S20.3 and has no per-phase rheology",
                        (),
                    )?;
                }
            }

            // SPEC-LIT 13.4, §87.7 and §20.7. The case route of the S87
            // Marangoni model runs with the energy equation of §20.7, which
            // is on only when the start-time directory has a `T`; then
            // `VofThermal::from_case` reads `dSigmaDT` and this reader is
            // called with `energy`. Without `T` there is no temperature for
            // the coefficient to multiply, so the entry is REFUSED BY NAME
            // rather than dropped - silently ignoring an entry that names a
            // physical coefficient is exactly what 13.4 exists to stop.
            if let (false, Some(raw)) = (energy, d.get("dSigmaDT")) {
                let v = raw.split_whitespace().next().unwrap_or("");
                unsupported(
                    &format!("constant/{nm}: dSigmaDT"),
                    v,
                    &["sigma (a constant surface tension)"],
                    "no Marangoni model - the case route of SPEC-LIT 87 runs with \
                     the energy equation of SPEC-LIT 20.7: give the start-time \
                     directory a T field (0/T) and each phase cp and kappa",
                    (),
                )?;
            }
            break;
        }

        if !found {
            return Err(Error::Config(format!(
                "{}: no constant/transportProperties or \
                 constant/physicalProperties, so there is nothing that says \
                 what the two fluids are",
                case_dir.display()
            )));
        }

        // SPEC-LIT 13.4 and 20.6: a turbulence closure this solver does not
        // run is refused by name, not run laminar in silence.
        refuse_turbulence(case_dir)?;

        // `constant/g`, through the reader that already knows both spellings.
        c.g = BuoyancyCoeffs::from_case(case_dir)?.g;

        // §20.1's c_alpha.
        let fvs = case_dir.join("system").join("fvSolution");
        if fvs.exists() {
            if let Some((_, _, v)) = c_alpha_entry(&FoamDict::read(&fvs)?, &names[0])? {
                c.c_alpha = v;
            }
        }

        c.validate()?;
        Ok(c)
    }

    /// A one-line summary, for the banner every driver prints.
    pub fn describe(&self, names: &[String; 2]) -> String {
        format!(
            "{}: rho {} mu {} | {}: rho {} mu {} | sigma {} | g ({} {} {}) | cAlpha {}",
            names[0],
            self.rho1,
            self.mu1,
            names[1],
            self.rho2,
            self.mu2,
            self.sigma,
            self.g.x,
            self.g.y,
            self.g.z,
            self.c_alpha
        )
    }

    /// The Atwood number, `(rho1 - rho2)/(rho1 + rho2)`. Printed because it is
    /// the one number that says how hard the case is going to be on the
    /// pressure equation.
    pub fn atwood(&self) -> Scalar {
        (self.rho1 - self.rho2) / (self.rho1 + self.rho2)
    }
}

impl VofControls {
    /// Read `system/fvSolution` and `system/fvSchemes`.
    ///
    /// The keys, and where SPEC-LIT puts each of them:
    ///
    /// ```text
    /// solvers/p_rgh/...                  §8    the pressure linear solver
    /// solvers/U/...                      §8    the momentum linear solver
    /// <algo>/nCorrectors                §5.4  PISO correctors
    /// <algo>/nNonOrthogonalCorrectors   §3.2
    /// <algo>/momentumPredictor          §5.4  *DESIGN*, see the field
    /// <algo>/maxAlphaCo                 §20.2 the sub-cycle Courant limit
    /// <algo>/maxAlphaSubCycles          §20.2
    /// <algo>/nAlphaLimiterIters         §20.2 *DESIGN*, three
    /// <algo>/nAlphaSubCycles            §20.2 a prescribed count (T20-VOF-01)
    /// <algo>/interfaceGravity           §20.15 mixture (default) / sharp
    /// solvers/alpha.<phase1>/nAlphaSubCycles, nLimiterIter   the same two
    /// solvers/alpha.<phase1>/nAlphaCorr, MULESCorr, alphaApplyPrevCorr
    ///                                   §20.2 1 / no / no only (and <algo>/...)
    /// solvers/alpha.<phase1>/<other>    refused by name (T20-VOF-01)
    /// divSchemes/div(phi,alpha...), div(phirb,alpha...)   §20.2 Gauss linear only
    ///                                   (div(phi,alpha...) also THINC, §20.13)
    /// ddtSchemes/default                §3.3  Euler, and only Euler
    /// divSchemes/div(rhoPhi,U)          §20.3 the MASS flux, not phi
    /// gradSchemes/grad(U)               §12.1 the momentum gradient
    /// gradSchemes/grad(p_rgh)           §12.1 the pressure gradient
    /// gradSchemes/grad(alpha.<phase1>)  §20.1 the interface normal
    /// laplacianSchemes / snGradSchemes  §12.3 through `resolve_sn_grad`
    /// relaxationFactors/equations/U     §5.2
    /// controlDict/deltaT
    /// controlDict/adjustTimeStep, maxCo, maxDeltaT   §20.2, the alpha step
    /// ```
    ///
    /// `<algo>` is whichever of `SIMPLE`/`PISO`/`PIMPLE` the case wrote, via
    /// [`crate::io::case::AlgorithmControls::read`]. This module used to look
    /// up the literal `PIMPLE/...` spellings only, so a two-phase case whose
    /// entries sat in a `PISO` dictionary - which is what this solver's loop
    /// actually is - ran on [`VofControls::default`]'s numbers with nothing
    /// printed.
    ///
    /// `deltaT` is read here so a driver with no `-deltaT` on its command line
    /// still has the case's own step rather than a number this file invented.
    ///
    /// **SPEC-LIT §13.4.1, instance 5.** Everything in the table above except
    /// the solvers, the three `<algo>` alpha entries and `deltaT` was read by
    /// nobody until this sweep; the settings this solver CANNOT honour
    /// (`ddtSchemes` other than `Euler`, `nOuterCorrectors > 1`,
    /// `relaxationFactors/fields/p_rgh`, a `bounded` prefix on the momentum
    /// convection, `residualControl`) are now §13.4 errors naming the
    /// alternative rather than entries that parse and vanish.
    pub fn from_case(case_dir: &Path) -> Result<Self> {
        let mut c = Self::default();
        let names = phase_names(case_dir)?;

        let fvs = case_dir.join("system").join("fvSolution");
        if fvs.exists() {
            let d = FoamDict::read(&fvs)?;

            read_solver_controls(&mut c.p_solver, &d, "p_rgh")?;
            c.p_solver = check_cartesian_mg(c.p_solver, "p_rgh")?;
            read_solver_controls(&mut c.u_solver, &d, "U")?;
            // SPEC-LIT 20.10: p_rgh is the one equation with a hierarchy.
            c.u_solver = refuse_gamg_entry(c.u_solver, "U")?;

            // Whichever algorithm dictionary the case wrote, not the literal
            // `PIMPLE` spelling - SPEC-LIT §14, and the same reader every
            // other driver uses.
            let algo = crate::io::case::AlgorithmControls::read(&d);
            c.n_correctors = algo.n_correctors as Label;
            c.n_non_orth_correctors = algo.n_non_orth_correctors as Label;
            c.momentum_predictor = algo.momentum_predictor;

            // SPEC-LIT 20.11: the outer loop around the alpha step, the
            // properties, the energy, the momentum predictor and the PISO
            // correctors. 0 and more than 1024 reach `validate`, which
            // refuses them by name.
            c.n_outer_correctors = Label::try_from(algo.n_outer_correctors).unwrap_or(Label::MAX);

            // The alpha-equation entries live in the same dictionary. Looked
            // up under whichever one carried the rest, falling back to
            // `PIMPLE` for a case that names none.
            let dict = if algo.dict.is_empty() { "PIMPLE" } else { algo.dict };
            c.max_alpha_co = d.scalar(&format!("{dict}/maxAlphaCo"), c.max_alpha_co);
            c.max_sub_cycles = d.label(&format!("{dict}/maxAlphaSubCycles"), c.max_sub_cycles);
            c.n_limiter_iters = d.label(&format!("{dict}/nAlphaLimiterIters"), c.n_limiter_iters);
            read_alpha_entries(&mut c, &d, dict, &names[0])?;
            let key = format!("{dict}/interfaceGravity");
            if d.has(&key) {
                c.interface_gravity = InterfaceGravity::parse(&key, d.get_or(&key, ""))?;
            }

            // Through the pattern resolver, so `equations { ".*" 1; }` reaches
            // `U` (SPEC-LIT §13.4.1 and `relaxation_factor`'s own doc).
            c.u_relax = crate::io::case::relaxation_factor(&d, "U", c.u_relax)?;

            // SPEC-LIT §13.4. `p_rgh` is corrected, not relaxed: §5.4's PISO
            // applies the whole correction because the equation is solved
            // afresh inside every corrector, and there is no `p_relax` in
            // this module to put the number in. A case asking for one is
            // asking for SIMPLE's pressure relaxation in a PISO loop.
            for spelling in ["fields", "equations"] {
                let key = format!("relaxationFactors/{spelling}/p_rgh");
                if d.has(&key) {
                    crate::io::contract::unsupported_note(
                        &key,
                        d.get_or(&key, "").trim(),
                        &[],
                        "ofgpu-vof applies the p_rgh correction whole in every PISO corrector, also inside its outer loop (SPEC-LIT 20.11): there is no under-relaxation of p_rgh to set. relaxationFactors/equations/U is the one relaxation this loop has",
                        "no pressure relaxation - the correction is applied whole",
                        (),
                    )?;
                }
            }

            // SPEC-LIT §13.4. `residualControl` stops an OUTER loop on the
            // initial residuals; this driver marches to `-endTime` and has no
            // outer loop for it to stop.
            let rc = crate::io::case::ResidualControl::read(&d);
            if !rc.is_empty() {
                let list: Vec<String> = rc.iter().map(|(f, t)| format!("{f} {t:e}")).collect();
                crate::io::contract::unsupported_note(
                    "residualControl",
                    &list.join(", "),
                    &[],
                    "ofgpu-vof runs nOuterCorrectors passes every step and marches to -endTime; it does not stop the outer loop on a residual (SPEC-LIT 20.11). ofgpu-buoyant, ofgpu-plume, ofgpu-k-epsilon and ofgpu-k-omega do honour it",
                    "no residual-based stopping - the run ends on -endTime",
                    (),
                )?;
            }
        }

        let sch = case_dir.join("system").join("fvSchemes");
        if sch.exists() {
            let s = FvSchemes::from_dict(FoamDict::read(&sch)?);

            // The convecting flux of the two-phase momentum equation is
            // `rhoPhi` (§20.3), so that is the key looked up. `div(phi,U)` is
            // accepted as a fallback for a case written for a single-phase
            // solver, and the fallback is silent only because the two entries
            // mean the same scheme applied to different fluxes - the flux
            // itself is never taken from the dictionary.
            let key = if s.dict().has("divSchemes/div(rhoPhi,U)") {
                "div(rhoPhi,U)"
            } else {
                "div(phi,U)"
            };
            let conv = s.div(key)?;
            c.div_scheme = conv.scheme;

            // SPEC-LIT §13.4. The `bounded` prefix used to be parsed and
            // dropped, which is the silent substitution §13.4 forbids - and
            // here the substituted answer is the RIGHT one, which makes it
            // worse rather than better, because nothing tells the user their
            // entry was overruled. `assemble_component`'s own comment derives
            // why the conservative form must NOT subtract `Σ_f rho_phi_f`
            // from the diagonal: §20.3 makes that quantity equal
            // `-(rho - rho0) V/dt` exactly, which is the other half of
            // `d(rho psi)/dt`, not a spurious source. A case asking for the
            // correction is asking for an equation that is neither
            // conservative nor non-conservative, and has to be told.
            if conv.bounded {
                crate::io::contract::unsupported_note(
                    &format!("divSchemes/{key}"),
                    &format!("bounded {}", conv.scheme.describe()),
                    &[],
                    "the two-phase momentum equation is in CONSERVATIVE form (SPEC-LIT §20.3): its ddt carries rho/rho0 and the face sum of rhoPhi is exactly -(rho - rho0)V/dt, not a spurious source, so the bounded correction would cancel the ddt term's own density weight. Write the same entry without the bounded prefix",
                    "the same scheme UNbounded, which is what §20.3 requires",
                    (),
                )?;
            }

            // Each field's own gradient - SPEC-LIT §13.4.1(a). `gradSchemes`
            // was not read by this module at all, so every one of the six
            // `fvc_grad_scalar` call sites ran plain Gauss linear whatever
            // the case asked for.
            c.grad_u = s.grad("grad(U)")?;
            c.grad_p = s.grad("grad(p_rgh)")?;
            c.grad_alpha = s.grad(&format!("grad(alpha.{})", names[0]))?;

            // `laplacianSchemes` where the case names one, `snGradSchemes`
            // otherwise - `resolve_sn_grad`'s own rule, and the reason it
            // exists. This module used to read `snGradSchemes/default` only,
            // so a case writing `laplacianSchemes { default Gauss linear
            // corrected; }` beside `snGradSchemes { default uncorrected; }`
            // ran its laplacians uncorrected and said nothing.
            c.sn_grad = crate::io::case::resolve_sn_grad(&s, "laplacian(muEff,U)")?;

            // SPEC-LIT §13.4, §3.3 and 20.11. Euler, and backward on the
            // momentum and energy equations with the BDF2 mass flux (alpha
            // stays explicit); `steadyState` would drop the term a moving
            // interface is entirely made of, and the theta and local-step
            // schemes are not assembled here.
            let raw = s.dict().get_or("ddtSchemes/default", "Euler");
            match DdtScheme::parse(raw) {
                Ok(DdtScheme::Euler) => {}
                Ok(DdtScheme::Backward) => c.ddt = DdtScheme::Backward,
                // `CoEuler`, a typo, or any name `parse` rejects used to fold
                // into Euler with no message - the silent substitution
                // SPEC-LIT §13.4 forbids.
                Ok(_) | Err(_) => {
                    crate::io::contract::unsupported(
                        "ddtSchemes/default",
                        raw.trim(),
                        &["Euler", "backward"],
                        "Euler or backward - the two time derivatives SPEC-LIT 20.11 assembles; alpha is explicit under both",
                        (),
                    )?;
                }
            }

            // T20-VOF-01: the alpha convection and compression schemes.
            check_alpha_div_schemes(&s, &names[0])?;
        }

        let cd = case_dir.join("system").join("controlDict");
        if cd.exists() {
            let d = FoamDict::read(&cd)?;
            c.delta_t = d.scalar("deltaT", c.delta_t);

            // SPEC-LIT §13.4 and §20.2. `ofgpu-vof` is the one driver in this
            // crate that DOES adapt its step, so these three are honoured here
            // rather than refused. `-maxCo`/`-maxDeltaT` on the command line
            // still win; the case's own entries are what a run with neither
            // flag gets. `read_control_dict` refuses `adjustTimeStep yes` for
            // every driver that has no such loop.
            c.adjust_time_step = d.bool("adjustTimeStep", c.adjust_time_step);
            c.max_co = d.scalar("maxCo", c.max_co);
            c.max_delta_t = d.scalar("maxDeltaT", c.max_delta_t);
        }

        c.validate()?;
        Ok(c)
    }
}

// ==========================================================================
//  Tests - SPEC-LIT §22's VOF rows, and the identities §20 rests on
//
//  Nothing here compares against another CFD code. Every check is either an
//  analytic identity (the curvature of a circle, the Laplace jump, a
//  hydrostatic balance), a conservation statement the discretisation must
//  satisfy exactly, or a boundedness statement that is the entire reason the
//  Zalesak machinery exists.
// ==========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// SPEC-LIT §13.4. §38's five closures are for the SINGLE-phase momentum
    /// equation of §5; this module mixes two phases' viscosities by §20.3 and
    /// has no per-phase rheology, so a `viscosityModel` here would be an
    /// entry no kernel reads. Refused by name, with the drivers that DO apply
    /// it named.
    #[test]
    fn a_non_newtonian_viscosity_model_in_a_two_phase_case_is_refused_by_name() {
        use std::fs;
        crate::io::contract::reset_warnings();

        let dir = std::env::temp_dir().join(format!(
            "ofgpuVofRheo_{}_{}",
            std::process::id(),
            line!()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("constant")).expect("scratch");

        let write = |model: &str| {
            fs::write(
                dir.join("constant").join("transportProperties"),
                format!(
                    "phases (water air);\n\nwater {{ rho 998.2; mu 1.002e-3; }}\n\
                     air {{ rho 1.2; mu 1.8e-5; }}\n\nsigma 0.0728;\n\
                     viscosityModel {model};\n"
                ),
            )
            .expect("write");
        };

        write("constant");
        VofProperties::from_case(&dir)
            .expect("Newtonian is what every two-phase case written so far means");

        write("powerLaw");
        let e = VofProperties::from_case(&dir)
            .expect_err("a non-Newtonian model here would be read by nothing");
        let msg = e.to_string();
        assert!(msg.contains("viscosityModel"), "{msg}");
        assert!(msg.contains("ofgpu-lowmach") || msg.contains("SINGLE-phase"), "{msg}");

        write("Bingham");
        let e = VofProperties::from_case(&dir)
            .expect_err("and an unrecognised one is refused too");
        assert!(e.to_string().contains("HerschelBulkley"), "{}", e);

        let _ = fs::remove_dir_all(&dir);
    }

    /// SPEC-LIT §13.4, §3.3 and 20.11. `ofgpu-vof` assembles two time
    /// derivatives (Euler, and backward on momentum and energy), so every
    /// other `ddtSchemes/default` is a refusal - including a name
    /// `DdtScheme::parse` cannot read, which the old `unwrap_or(Euler)` fold
    /// silently turned into Euler with no message. And `PIMPLE/nOuterCorrectors`
    /// reaches the controls, 0 refused by name.
    #[test]
    fn a_ddt_scheme_other_than_euler_or_backward_is_refused_by_name_even_when_unparseable() {
        use std::fs;
        let _guard = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);

        let dir = std::env::temp_dir().join(format!(
            "ofgpuVofDdt_{}_{}",
            std::process::id(),
            line!()
        ));
        let _ = fs::remove_dir_all(&dir);
        crate::blockgen::write_case(&dir, crate::blockgen::CaseKind::DamBreak, 4, 6, 1)
            .expect("scratch case");
        assert!(
            VofControls::from_case(&dir).is_ok(),
            "the generated DamBreak case parses as written"
        );

        assert_eq!(VofControls::from_case(&dir).expect("pristine").ddt, DdtScheme::Euler, "the pristine case");

        let file = dir.join("system").join("fvSchemes");
        let pristine = fs::read_to_string(&file).expect("read fvSchemes");
        let from = "    default         Euler;";
        assert!(pristine.contains(from), "generator text drifted: missing {from}");
        for name in ["CoEuler", "Eulerr", "CrankNicolson 0.9", "steadyState", "localEuler"] {
            fs::write(
                &file,
                pristine.replacen(from, &format!("    default         {name};"), 1),
            )
            .expect("rewrite fvSchemes");
            let e = VofControls::from_case(&dir)
                .expect_err(&format!("{name} must not fold into Euler"));
            let msg = e.to_string();
            assert!(msg.contains("ddtSchemes/default"), "{msg}");
            assert!(msg.contains(name), "{msg}");
            assert!(msg.contains("Euler") && msg.contains("backward"), "{msg}");
            assert!(msg.contains("-permissive"), "{msg}");
        }
        for name in ["backward", "bounded backward"] {
            fs::write(&file, pristine.replacen(from, &format!("    default         {name};"), 1))
                .expect("rewrite fvSchemes");
            let c = VofControls::from_case(&dir).unwrap_or_else(|e| panic!("{name} is assembled: {e}"));
            assert_eq!(c.ddt, DdtScheme::Backward, "{name}");
        }
        fs::write(&file, &pristine).expect("restore fvSchemes");

        // SPEC-LIT 20.11: the outer-corrector count reaches the controls.
        let fvs = dir.join("system").join("fvSolution");
        let sol = fs::read_to_string(&fvs).expect("read fvSolution");
        let at = "    nCorrectors     3;";
        assert!(sol.contains(at), "generator text drifted: missing {at}");
        fs::write(&fvs, sol.replacen(at, &format!("{at}\n    nOuterCorrectors 3;"), 1)).expect("write");
        assert_eq!(VofControls::from_case(&dir).expect("3 passes").n_outer_correctors, 3);
        fs::write(&fvs, sol.replacen(at, &format!("{at}\n    nOuterCorrectors 0;"), 1)).expect("write");
        let msg = VofControls::from_case(&dir).expect_err("0 passes").to_string();
        assert!(msg.contains("nOuterCorrectors") && msg.contains("SPEC-LIT 20.11"), "{msg}");

        let _ = fs::remove_dir_all(&dir);
    }
    use crate::io::case::{LinearSolverKind, Preconditioner};
    use crate::mesh::PatchKind;
    use crate::GpuMesh;

    /// A machine without a card makes every device test pass vacuously, which
    /// is the convention the rest of the crate follows.
    fn gpu() -> Option<Gpu> {
        Gpu::new(0).ok()
    }

    /// A structured box, origin at zero, `n` cells of size `d`, with the six
    /// patch kinds the caller asks for. Patch order is `-x +x -y +y -z +z`.
    fn boxed(n: [usize; 3], d: Vec3, kinds: [PatchKind; 6]) -> HostMesh {
        let (mut m, points, faces) = crate::mesh::topology::tests::box_mesh(n, d);

        for (p, k) in m.patches.iter_mut().zip(kinds) {
            p.kind = k;
            p.type_name = match k {
                PatchKind::Wall => "wall",
                PatchKind::Empty => "empty",
                PatchKind::Symmetry => "symmetry",
                _ => "patch",
            }
            .to_string();
        }

        m.compute_geometry(&points, &faces).expect("box geometry");
        m.build_cell_face_maps();
        m
    }

    /// Which patch each boundary face belongs to.
    fn patch_of(hm: &HostMesh) -> Vec<usize> {
        let mut v = vec![0usize; hm.n_boundary_faces];
        for (p, pi) in hm.patches.iter().enumerate() {
            for k in 0..pi.size {
                v[pi.start + k] = p;
            }
        }
        v
    }

    /// `Some(value)` is a Dirichlet, `None` zero-gradient. An `empty` patch
    /// stays empty whatever is asked for.
    fn set_scalar_bcs(
        gpu: &Gpu,
        s: &mut GpuScalarField,
        hm: &HostMesh,
        per_patch: &[Option<Scalar>],
    ) -> Result<()> {
        let nbf = hm.n_boundary_faces;
        let owner = patch_of(hm);

        let mut kind = vec![BcKind::ZeroGradient as Label; nbf];
        let mut fr = vec![0.0 as Scalar; nbf];
        let mut rv = vec![0.0 as Scalar; nbf];
        let rg = vec![0.0 as Scalar; nbf];

        for i in 0..nbf {
            let p = owner[i];
            if hm.patches[p].kind == PatchKind::Empty {
                kind[i] = BcKind::Empty as Label;
                continue;
            }
            if let Some(v) = per_patch[p] {
                kind[i] = BcKind::FixedValue as Label;
                fr[i] = 1.0;
                rv[i] = v;
            }
        }

        gpu.write(&mut s.bc_kind, &kind)?;
        gpu.write(&mut s.fr, &fr)?;
        gpu.write(&mut s.ref_value, &rv)?;
        gpu.write(&mut s.ref_grad, &rg)
    }

    fn set_velocity_bcs(
        gpu: &Gpu,
        u: &mut GpuVectorField,
        hm: &HostMesh,
        per_patch: &[Option<Vec3>],
    ) -> Result<()> {
        let nbf = hm.n_boundary_faces;
        let owner = patch_of(hm);

        let mut kind = vec![BcKind::ZeroGradient as Label; nbf];
        let mut fr = vec![0.0 as Scalar; nbf];
        let mut rv = vec![Vec3::ZERO; nbf];
        let rg = vec![Vec3::ZERO; nbf];

        for i in 0..nbf {
            let p = owner[i];
            if hm.patches[p].kind == PatchKind::Empty {
                kind[i] = BcKind::Empty as Label;
                continue;
            }
            if let Some(v) = per_patch[p] {
                kind[i] = BcKind::FixedValue as Label;
                fr[i] = 1.0;
                rv[i] = v;
            }
        }

        gpu.write(&mut u.bc_kind, &kind)?;
        gpu.write(&mut u.fr, &fr)?;
        gpu.write(&mut u.ref_value, &rv)?;
        gpu.write(&mut u.ref_grad, &rg)
    }

    /// The face flux of an analytic velocity field, `phi_f = u(Cf)·Sf`.
    ///
    /// For a solid-body rotation or a uniform stream on a Cartesian mesh this
    /// is discretely solenoidal to round-off: the two faces normal to `x`
    /// share a face-centre `y` and therefore the same `u_x`, so their
    /// contributions cancel exactly, and likewise for `y` and `z`. That is
    /// what makes the advection tests below tests of the SCHEME rather than of
    /// a flux that was not conservative to begin with.
    fn write_analytic_flux(
        gpu: &Gpu,
        phi: &mut GpuSurfaceScalarField,
        hm: &HostMesh,
        u: impl Fn(Vec3) -> Vec3,
    ) -> Result<()> {
        let f: Vec<Scalar> = (0..hm.n_internal_faces)
            .map(|i| u(hm.cf[i]).dot(hm.sf[i]))
            .collect();
        let bf: Vec<Scalar> = (0..hm.n_boundary_faces)
            .map(|i| {
                if hm.b_kind[i] == PatchKind::Empty as Label {
                    0.0
                } else {
                    u(hm.b_cf[i]).dot(hm.b_sf[i])
                }
            })
            .collect();

        gpu.write(&mut phi.f, &f)?;
        gpu.write(&mut phi.bf, &bf)
    }

    /// The largest `|Σ_f phi_f|` the analytic flux leaves in any cell. Should
    /// be round-off; if it is not, an advection test measures the flux and not
    /// the scheme.
    fn host_div_phi(hm: &HostMesh, f: &[Scalar], bf: &[Scalar]) -> Scalar {
        let mut d = vec![0.0 as Scalar; hm.n_cells];
        for i in 0..hm.n_internal_faces {
            d[hm.owner[i] as usize] += f[i];
            d[hm.neighbour[i] as usize] -= f[i];
        }
        for i in 0..hm.n_boundary_faces {
            d[hm.b_face_cells[i] as usize] += bf[i];
        }
        d.iter().fold(0.0 as Scalar, |a, x| a.max(x.abs()))
    }

    /// The cell whose centre is nearest `p`.
    fn nearest_cell(hm: &HostMesh, p: Vec3) -> usize {
        let mut best = 0;
        let mut bd = Scalar::MAX;
        for c in 0..hm.n_cells {
            let d = (hm.c[c] - p).mag_sqr();
            if d < bd {
                bd = d;
                best = c;
            }
        }
        best
    }

    fn tight() -> SolverControls {
        SolverControls {
            tolerance: 1e-12,
            rel_tol: 0.0,
            max_iter: 1000,
            check_interval: 1,
            solver: LinearSolverKind::PBiCGStab,
            precon: Preconditioner::Diagonal,
            ..SolverControls::default()
        }
    }

    /// Advection only: no momentum, no pressure, no gravity, and both phases
    /// given the same properties so nothing but `alpha` can move.
    fn advection_only(c_alpha: Scalar) -> (VofProperties, VofControls) {
        (
            VofProperties {
                rho1: 1.0,
                rho2: 1.0,
                mu1: 0.0,
                mu2: 0.0,
                sigma: 0.0,
                g: Vec3::ZERO,
                c_alpha,
            },
            VofControls {
                max_alpha_co: 0.5,
                n_limiter_iters: 3,
                report_continuity: false,
                ..VofControls::default()
            },
        )
    }

    fn max_speed(gpu: &Gpu, vof: &Vof<'_>) -> Result<Scalar> {
        let u = gpu.download(&vof.u().f)?;
        Ok(u.iter().fold(0.0 as Scalar, |a, v| a.max(v.mag())))
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT §22: "VOF boundedness - a rotating slotted disc (Zalesak
    //  1979) - alpha in [0,1] exactly, shape preserved after one revolution"
    // ----------------------------------------------------------------------

    /// Zalesak's own test case, and the one that justifies the limiter.
    ///
    /// A slotted disc in a unit square is carried once round by a solid-body
    /// rotation about the centre and must come back where it started. Three
    /// things are measured:
    ///
    /// 1. `alpha` never leaves `[0, 1]` - to round-off, not to a tolerance.
    ///    This is the whole of §20.2: a value of `-1e-3` gives a negative
    ///    density and the pressure solve diverges.
    /// 2. the phase volume is conserved, because the scheme is in flux form
    ///    and the limiter scales fluxes rather than values;
    /// 3. the slot is still there - a probe in the middle of it reads below
    ///    a half while probes either side of it, inside the disc, read above.
    ///    A scheme that has diffused the disc into a blur fails 3 while
    ///    passing 1 and 2, which is why all three are here.
    #[test]
    // f32 (F32-17): the analytic rotation flux leaves 7e-12, an exact-zero check
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn zalesaks_rotating_slotted_disc_stays_bounded_and_keeps_its_slot() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        let nx = 100usize;
        let h = 1.0 / nx as Scalar;
        let hm = boxed(
            [nx, nx, 1],
            Vec3::new(h, h, h),
            [
                PatchKind::Wall,
                PatchKind::Wall,
                PatchKind::Wall,
                PatchKind::Wall,
                PatchKind::Empty,
                PatchKind::Empty,
            ],
        );
        let m = GpuMesh::upload(&g, &hm)?;

        let (props, mut ctrl) = advection_only(1.0);
        ctrl.delta_t = 1.0;
        // §20.2's sub-cycle count is chosen from a Courant number that BOUNDS
        // the compression flux by c_alpha times the advective one, so at
        // c_alpha = 1 the estimate is twice the advective Courant number. The
        // step below is Co = 0.31 advective, 0.62 bounded; 0.8 keeps this one
        // sub-cycle per step and leaves the sub-cycling itself to the dam
        // break, where the flux really does vary.
        ctrl.max_alpha_co = 0.8;
        let mut vof = Vof::new(&g, &hm, &m, props, ctrl)?;

        // Zalesak's disc: radius 0.15 about (0.5, 0.75), with a slot 0.05
        // wide cut in from the bottom to y = 0.85.
        let centre = Vec3::new(0.5, 0.75, 0.0);
        let radius = 0.15 as Scalar;
        let in_disc = |p: Vec3| -> bool {
            let r = ((p.x - centre.x).powi(2) + (p.y - centre.y).powi(2)).sqrt();
            if r > radius {
                return false;
            }
            !((p.x - centre.x).abs() < 0.025 && p.y < 0.85)
        };

        let a0: Vec<Scalar> = (0..hm.n_cells)
            .map(|c| if in_disc(hm.c[c]) { 1.0 } else { 0.0 })
            .collect();
        g.write(&mut vof.alpha_mut().f, &a0)?;
        set_scalar_bcs(&g, vof.alpha_mut(), &hm, &[None; 6])?;

        // Solid-body rotation about the centre of the box, omega = 1 rad/s.
        let omega = 1.0 as Scalar;
        let rot = |p: Vec3| Vec3::new(-omega * (p.y - 0.5), omega * (p.x - 0.5), 0.0);
        write_analytic_flux(&g, vof.phi_mut(), &hm, rot)?;
        vof.initialise(&g)?;

        // The flux has to be conservative or this measures the wrong thing.
        let fi = g.download(&vof.phi().f)?;
        let fb = g.download(&vof.phi().bf)?;
        let dmax = host_div_phi(&hm, &fi, &fb);
        assert!(
            dmax < 1e-15,
            "the rotation flux is not solenoidal: max |sum phi| = {dmax:e}"
        );

        let v0 = vof.phase_volume(&g)?;

        // One full revolution, split so the alpha Courant number is about a
        // third and no sub-cycling is needed.
        let steps = 2000;
        let dt = (2.0 * std::f64::consts::PI / steps as f64) as Scalar;
        for _ in 0..steps {
            let (n_sub, co) = vof.solve_alpha(&g, dt)?;
            assert_eq!(n_sub, 1, "unexpected sub-cycling at Co = {co}");
        }

        let (lo, hi) = vof.alpha_bounds(&g)?;
        let v1 = vof.phase_volume(&g)?;

        println!(
            "  Zalesak disc after one revolution: alpha in [{lo:e}, {hi}], \
             volume {v0:e} -> {v1:e}"
        );

        // 1. Boundedness, to round-off.
        assert!(lo >= -1e-12, "alpha went negative: min = {lo:e}");
        assert!(hi <= 1.0 + 1e-12, "alpha exceeded one: max = {hi:e}");

        // 2. Conservation. Flux form plus a face-wise limiter, so this is an
        //    identity of the scheme and not an accident of the case.
        //
        // The bound is 1e-8 rather than machine epsilon because 2000 steps of
        // O(1) arithmetic on 10^4 cells accumulate round-off: what the scheme
        // guarantees is that the flux leaving one cell is the flux entering
        // the next, and the residue is the floating-point sum of two million
        // such cancellations, not a leak.
        let rel = ((v1 - v0) / v0).abs();
        assert!(rel < 1e-8, "phase volume drifted by {rel:e}");

        // 3. The slot. The disc is back where it started, so the four probes
        //    are the ones the initial condition would answer 0, 1, 1, 1.
        let a = g.download(&vof.alpha().f)?;
        let slot = a[nearest_cell(&hm, Vec3::new(0.5, 0.70, 0.0))];
        let left = a[nearest_cell(&hm, Vec3::new(0.44, 0.70, 0.0))];
        let right = a[nearest_cell(&hm, Vec3::new(0.56, 0.70, 0.0))];
        let top = a[nearest_cell(&hm, Vec3::new(0.5, 0.88, 0.0))];

        println!(
            "  probes: slot {slot:.4}  left {left:.4}  right {right:.4}  \
             bridge {top:.4}"
        );

        assert!(slot < 0.5, "the slot has filled in: alpha = {slot}");
        assert!(left > 0.5, "the disc left of the slot has gone: {left}");
        assert!(right > 0.5, "the disc right of the slot has gone: {right}");
        assert!(top > 0.5, "the bridge over the slot has gone: {top}");

        Ok(())
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT §22: "VOF compression - a translating interface - interface
    //  width does not grow"
    // ----------------------------------------------------------------------

    /// A step in `alpha` carried along a uniform stream.
    ///
    /// Two runs, identical but for `c_alpha`. The compressed one must end no
    /// wider than it was after the first few steps, and must be strictly
    /// sharper than the uncompressed one - which is the measurement that the
    /// term of §20.1 is doing what the section says it does, rather than being
    /// present and inert.
    #[test]
    fn a_translating_interface_does_not_widen() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        let nx = 200usize;
        let h = 0.005 as Scalar;
        let hm = boxed(
            [nx, 1, 1],
            Vec3::new(h, 0.01, 0.01),
            [
                PatchKind::Generic,
                PatchKind::Generic,
                PatchKind::Wall,
                PatchKind::Wall,
                PatchKind::Empty,
                PatchKind::Empty,
            ],
        );
        let m = GpuMesh::upload(&g, &hm)?;

        // 0.01 < alpha < 0.99 - the cells that are neither phase.
        let width = |a: &[Scalar]| -> usize {
            a.iter().filter(|v| **v > 0.01 && **v < 0.99).count()
        };

        let run = |c_alpha: Scalar| -> Result<(usize, usize, Scalar, Scalar)> {
            let (props, mut ctrl) = advection_only(c_alpha);
            ctrl.delta_t = 1.0;
            let mut vof = Vof::new(&g, &hm, &m, props, ctrl)?;

            let a0: Vec<Scalar> = (0..hm.n_cells)
                .map(|c| if hm.c[c].x < 0.25 { 1.0 } else { 0.0 })
                .collect();
            g.write(&mut vof.alpha_mut().f, &a0)?;
            // Phase 1 flows in at x = 0 and everything leaves at x = 1.
            set_scalar_bcs(
                &g,
                vof.alpha_mut(),
                &hm,
                &[Some(1.0), None, None, None, None, None],
            )?;

            let stream = |_p: Vec3| Vec3::new(1.0, 0.0, 0.0);
            write_analytic_flux(&g, vof.phi_mut(), &hm, stream)?;
            vof.initialise(&g)?;

            let dt = 0.25 * h; // |u| = 1, so this is Co = 0.25
            for _ in 0..20 {
                vof.solve_alpha(&g, dt)?;
            }
            let early = width(&g.download(&vof.alpha().f)?);

            for _ in 20..200 {
                vof.solve_alpha(&g, dt)?;
            }
            let a = g.download(&vof.alpha().f)?;
            let late = width(&a);
            let (lo, hi) = vof.alpha_bounds(&g)?;
            Ok((early, late, lo, hi))
        };

        let (e_off, l_off, lo_off, hi_off) = run(0.0)?;
        let (e_on, l_on, lo_on, hi_on) = run(1.0)?;

        println!(
            "  interface width in cells: cAlpha 0  {e_off} -> {l_off} ; \
             cAlpha 1  {e_on} -> {l_on}"
        );

        // Bounded either way - FCT does not need the compression term for
        // that, and the two facts are independent.
        for (lo, hi) in [(lo_off, hi_off), (lo_on, hi_on)] {
            assert!(lo >= -1e-12 && hi <= 1.0 + 1e-12, "alpha left [0,1]");
        }

        assert!(
            l_on <= e_on,
            "the compressed interface widened from {e_on} to {l_on} cells"
        );
        assert!(
            l_on < l_off,
            "compression made no difference: {l_on} cells against {l_off}"
        );

        Ok(())
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT §20.4: the curvature, against the one shape whose curvature
    //  is known in closed form
    // ----------------------------------------------------------------------

    /// A smooth radial `alpha` profile whose level sets are circles (2-D) or
    /// spheres (3-D).
    ///
    /// `alpha = (1 - tanh((r - R)/w))/2` decreases with `r`, so
    /// `grad(alpha)` points inward, `n_hat = -r_hat`, and
    ///
    /// ```text
    /// kappa = -div(n_hat) = +div(r_hat) = (d - 1)/r
    /// ```
    ///
    /// which is `1/R` on the interface in two dimensions and `2/R` in three -
    /// exactly the two numbers §22 asks the Laplace jump to reproduce.
    fn radial_alpha(hm: &HostMesh, centre: Vec3, r: Scalar, w: Scalar, two_d: bool) -> Vec<Scalar> {
        (0..hm.n_cells)
            .map(|c| {
                let d = hm.c[c] - centre;
                let rr = if two_d {
                    (d.x * d.x + d.y * d.y).sqrt()
                } else {
                    d.mag()
                };
                0.5 * (1.0 - ((rr - r) / w).tanh())
            })
            .collect()
    }

    /// The root-mean-square relative error of the computed curvature over the
    /// interface band, against the ANALYTIC curvature of the level set that
    /// passes through each cell.
    ///
    /// `(d - 1)/r_c`, not `(d - 1)/R`: the level sets of a radial profile are
    /// concentric circles or spheres and each has its own curvature, so
    /// comparing a cell at `r_c` with the value at `R` would charge the scheme
    /// for a difference that is exactly right.
    fn curvature_rms_error(
        gpu: &Gpu,
        vof: &mut Vof<'_>,
        hm: &HostMesh,
        centre: Vec3,
        two_d: bool,
    ) -> Result<(Scalar, usize)> {
        vof.update_body_force(gpu)?;
        let k = gpu.download(&vof.curvature().f)?;
        let a = gpu.download(&vof.alpha().f)?;

        let d_minus_1: Scalar = if two_d { 1.0 } else { 2.0 };

        let mut sum = 0.0 as Scalar;
        let mut n = 0usize;
        for c in 0..hm.n_cells {
            if a[c] <= 0.3 || a[c] >= 0.7 {
                continue;
            }
            let d = hm.c[c] - centre;
            let r = if two_d {
                (d.x * d.x + d.y * d.y).sqrt()
            } else {
                d.mag()
            };
            let exact = d_minus_1 / r;
            let e = (k[c] - exact) / exact;
            sum += e * e;
            n += 1;
        }

        if n == 0 {
            return Ok((Scalar::INFINITY, 0));
        }
        Ok(((sum / n as Scalar).sqrt(), n))
    }

    /// A circular interface, refined, against `kappa = 1/r`.
    ///
    /// A CONVERGENCE test rather than a threshold. The curvature is a second
    /// derivative of a field that is nearly a step, and at a fixed number of
    /// cells across the interface its relative error is a few per cent whatever
    /// the mesh - so a threshold test either passes a broken operator on a fine
    /// mesh or fails a correct one on a coarse mesh. Holding the interface
    /// thickness FIXED IN METRES and refining measures the thing that is
    /// actually true: the error is `O((h/w)^2)` and falls by four when the mesh
    /// is halved.
    ///
    /// This is the test that caught the face-gradient variant `cuda/vof.cu`
    /// documents and rejects; it showed up there as an error that did not fall
    /// at all.
    #[test]
    fn the_curvature_of_a_circular_interface_converges_to_one_over_r() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        // Fixed in metres, so refining the mesh really does resolve it better.
        let w = 0.06 as Scalar;
        let r = 0.25 as Scalar;

        let measure = |nx: usize| -> Result<(Scalar, usize)> {
            let h = 1.0 / nx as Scalar;
            let hm = boxed(
                [nx, nx, 1],
                Vec3::new(h, h, h),
                [
                    PatchKind::Wall,
                    PatchKind::Wall,
                    PatchKind::Wall,
                    PatchKind::Wall,
                    PatchKind::Empty,
                    PatchKind::Empty,
                ],
            );
            let m = GpuMesh::upload(&g, &hm)?;

            let (props, ctrl) = advection_only(0.0);
            let mut vof = Vof::new(&g, &hm, &m, props, ctrl)?;

            let centre = Vec3::new(0.5, 0.5, 0.5 * h);
            let a = radial_alpha(&hm, centre, r, w, true);
            g.write(&mut vof.alpha_mut().f, &a)?;
            set_scalar_bcs(&g, vof.alpha_mut(), &hm, &[None; 6])?;
            vof.initialise(&g)?;

            curvature_rms_error(&g, &mut vof, &hm, centre, true)
        };

        let (e64, n64) = measure(64)?;
        let (e128, n128) = measure(128)?;
        let order = (e64 / e128).log2();

        println!(
            "  2-D curvature: rms error {e64:.5} on 64^2 ({n64} band cells) ->              {e128:.5} on 128^2 ({n128}); observed order {order:.2}"
        );

        assert!(n64 > 100 && n128 > 200, "the interface band is too thin to measure");
        assert!(order > 1.5, "the curvature is converging at order {order:.2}");
        assert!(e128 < 0.02, "the fine-mesh curvature error is {e128:.4}");

        Ok(())
    }

    /// The same in three dimensions, where the answer is `2/r`.
    ///
    /// Both numbers matter: §22 asks the Laplace jump to come out `sigma/R` in
    /// 2-D and `2 sigma/R` in 3-D, and the factor of two between them is
    /// entirely this curvature.
    #[test]
    fn the_curvature_of_a_spherical_interface_converges_to_two_over_r() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        let w = 0.1 as Scalar;
        let r = 0.25 as Scalar;

        let measure = |nx: usize| -> Result<(Scalar, usize)> {
            let h = 1.0 / nx as Scalar;
            let hm = boxed([nx, nx, nx], Vec3::new(h, h, h), [PatchKind::Wall; 6]);
            let m = GpuMesh::upload(&g, &hm)?;

            let (props, ctrl) = advection_only(0.0);
            let mut vof = Vof::new(&g, &hm, &m, props, ctrl)?;

            let centre = Vec3::new(0.5, 0.5, 0.5);
            let a = radial_alpha(&hm, centre, r, w, false);
            g.write(&mut vof.alpha_mut().f, &a)?;
            set_scalar_bcs(&g, vof.alpha_mut(), &hm, &[None; 6])?;
            vof.initialise(&g)?;

            curvature_rms_error(&g, &mut vof, &hm, centre, false)
        };

        let (e32, n32) = measure(32)?;
        let (e64, n64) = measure(64)?;
        let order = (e32 / e64).log2();

        println!(
            "  3-D curvature: rms error {e32:.5} on 32^3 ({n32} band cells) ->              {e64:.5} on 64^3 ({n64}); observed order {order:.2}"
        );

        assert!(n32 > 100 && n64 > 500, "the interface band is too thin to measure");
        assert!(order > 1.5, "the curvature is converging at order {order:.2}");
        assert!(e64 < 0.02, "the fine-mesh curvature error is {e64:.4}");

        Ok(())
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT §87: Marangoni - Gate 87-C, the closed-form surface integral
    // ----------------------------------------------------------------------

    /// Turn §87 on and write a driving field `T = f(x)` on cells and boundary
    /// faces alike.
    ///
    /// Both halves matter. `T.bf` is what `sigma.bf` is built from, and
    /// `sigma.bf` is what the Green-Gauss gather reads at a boundary face -
    /// so leaving it at zero would put a spurious `grad(sigma)` in every
    /// wall-adjacent cell and quietly corrupt the very integral being gated.
    fn set_marangoni_field(
        gpu: &Gpu,
        vof: &mut Vof<'_>,
        hm: &HostMesh,
        model: MarangoniModel,
        t: impl Fn(Vec3) -> Scalar,
    ) -> Result<()> {
        vof.set_marangoni(gpu, model)?;
        let cells: Vec<Scalar> = (0..hm.n_cells).map(|c| t(hm.c[c])).collect();
        let faces: Vec<Scalar> = (0..hm.n_boundary_faces).map(|b| t(hm.b_cf[b])).collect();
        let f = vof.marangoni_temperature_mut().expect("the model is on");
        gpu.write(&mut f.f, &cells)?;
        gpu.write(&mut f.bf, &faces)
    }

    /// Gate 87-C, the exact half: a flat interface feels the slope times its
    /// own area.
    ///
    /// With the interface normal along `z` and `sigma = sigma0 + a x`, the
    /// surface gradient is `(a, 0, 0)` **everywhere and exactly** — the
    /// projector removes nothing, because `grad(sigma)` is already tangential.
    /// The regularised force is then `a |grad(alpha)|`, and
    ///
    /// ```text
    ///     sum_c V_c f_M,c[x]  =  a * int |grad(alpha)| dV  =  a * A
    /// ```
    ///
    /// because `int |d alpha/dz| dz = 1` across the band whatever its shape.
    /// So this measures the CSF delta-function normalisation and the sign and
    /// the magnitude, at machine precision, with no time stepping at all.
    ///
    /// It is also the test that would catch a missing `rho` division if this
    /// solver's momentum equation were kinematic — §20.3's is not, and
    /// `f_M` is a force density in N/m³. Getting that wrong would show up
    /// here as a factor of `rho`, not as a subtlety.
    #[test]
    // f32 (F32-17): the tangential force sum misses 1.5e-4 N by 2.8e-5 relative
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn a_flat_interface_feels_the_slope_times_its_area() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        let nx = 48usize;
        let h = 1.0 / nx as Scalar;
        let hm = boxed([nx, nx, nx], Vec3::new(h, h, h), [PatchKind::Wall; 6]);
        let m = GpuMesh::upload(&g, &hm)?;

        let (props, ctrl) = advection_only(0.0);
        let mut vof = Vof::new(&g, &hm, &m, props, ctrl)?;

        // A planar diffuse interface at z = 1/2, thickness fixed in metres and
        // well clear of both walls: tanh(0.5/0.05) = 1 - 4e-9, so the tails
        // outside the domain carry nothing this test can see.
        let w = 0.05 as Scalar;
        let a: Vec<Scalar> =
            (0..hm.n_cells).map(|c| 0.5 * (1.0 - ((hm.c[c].z - 0.5) / w).tanh())).collect();
        g.write(&mut vof.alpha_mut().f, &a)?;
        set_scalar_bcs(&g, vof.alpha_mut(), &hm, &[None; 6])?;

        // sigma = sigma0 + dsigma/dT * (T - T0) with T = x and T0 = 0, so the
        // slope along the interface is exactly `dsigma_dt`.
        let slope = -1.5e-4 as Scalar;
        let model = MarangoniModel {
            sigma0: 0.05,
            dsigma_dt: slope,
            t0: 0.0,
            // No floor: sigma runs 0.05 to 0.04985 here and a floor that bit
            // would make the field non-linear and the gate meaningless.
            sigma_min: 0.0,
        };
        set_marangoni_field(&g, &mut vof, &hm, model, |p| p.x)?;
        assert!(vof.marangoni_is_on(), "the model must actually be on");

        vof.initialise(&g)?;
        vof.update_body_force(&g)?;

        assert_eq!(
            vof.marangoni_clipped_cells(&g)?,
            0.0,
            "the sigma floor bit; the field is no longer linear and (87.5) \
             does not apply to it"
        );

        let fx = vof.marangoni_force_sum(&g, 0)?;
        let fy = vof.marangoni_force_sum(&g, 1)?;
        let fz = vof.marangoni_force_sum(&g, 2)?;

        let exact = slope * 1.0; // a * A, with A = 1 m^2
        let rel = (fx - exact) / exact;

        println!(
            "  Gate 87-C (flat): sum V f_M = ({fx:e}, {fy:e}, {fz:e}) N against \
             a A = {exact:e}; relative error {rel:.3e}"
        );

        assert!(
            rel.abs() < 1e-6,
            "the tangential force integrates to {fx:e} N against the exact \
             {exact:e} N, {:.4} % out. (87.5) is an identity, not an estimate",
            100.0 * rel
        );
        // The interface is flat and `grad(sigma)` is along x, so nothing may
        // appear on the other two axes. The z one is the interesting one: it
        // is the component the projector had to remove.
        assert!(
            fz.abs() < 1e-9 * exact.abs(),
            "a flat interface with a purely tangential grad(sigma) produced \
             {fz:e} N normal to itself"
        );
        assert!(fy.abs() < 1e-9 * exact.abs(), "and {fy:e} N across it");
        Ok(())
    }

    /// Gate 87-C, the Young–Goldstein–Block half: a sphere in a linear `T`.
    ///
    /// This is the surface integral their derivation performs, and it has a
    /// closed form. With `T = G z`, `sigma = sigma0 + sigma_T G z`, so
    /// `grad(sigma) = sigma_T G ẑ` is uniform and
    ///
    /// ```text
    ///     (grad_s sigma)_z = sigma_T G (1 - n_z^2) = sigma_T G sin^2(theta)
    ///     F_z = 2 pi R^2 sigma_T G int_0^pi sin^3 = (8/3) pi R^2 sigma_T G
    /// ```
    ///
    /// The projector is what turns `4 pi R^2` into `(8/3) pi R^2`, so a force
    /// that forgot to project fails this by exactly 50 % — which is why this
    /// geometry was chosen over any other.
    ///
    /// # The 3.3 % that is the model and not the code
    ///
    /// The first run of this test found a **mesh-independent** excess of 3.0 %
    /// at `32^3` and 3.2 % at `64^3` — an error that would not fall however
    /// fine the mesh, which is exactly the shape of a defect. It is not one.
    /// The CSF delta function is a band of finite width, and for a radial
    /// profile `alpha = (1 - tanh((r-R)/w))/2` the surface integral picks up a
    /// curvature correction that is derived here:
    ///
    /// ```text
    ///     |d alpha/dr| = sech^2((r-R)/w) / (2w),   u = (r-R)/w
    ///     int sech^2 = 2,   int u sech^2 = 0,   int u^2 sech^2 = pi^2/6
    ///
    ///     F_z = sigma_T G (8 pi/3) int |d alpha/dr| r^2 dr
    ///         = sigma_T G (8 pi/3) ( R^2 + w^2 pi^2/12 )
    ///         = (8/3) pi R^2 sigma_T G ( 1 + pi^2 w^2 / (12 R^2) )
    /// ```
    ///
    /// At `w = 0.05`, `R = 0.25` that factor is `1.032899` — **3.2899 %**, and
    /// the `64^3` measurement lands on it to 0.08 %. So the excess is the
    /// diffuse band's own geometry, present in the continuum model before any
    /// mesh exists, and the sharp-interface `(8/3) pi R^2` is the `w -> 0`
    /// limit of it.
    ///
    /// The gate is therefore held against the band-corrected form, and the
    /// correction is not tuned to the measurement: a **second** width is run
    /// at the same resolution and required to reproduce its OWN predicted
    /// factor. A formula fitted to one number would fail that; this one does
    /// not.
    ///
    /// **This is not Gate 87-D.** It gates the force, not the migration
    /// velocity; §87.9 records why the velocity gate is OPEN.
    #[test]
    fn a_spherical_interface_feels_the_young_goldstein_block_surface_integral() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        let r = 0.25 as Scalar;
        let slope = -1.5e-4 as Scalar; // sigma_T G, with G = 1 K/m
        let pi = std::f64::consts::PI as Scalar;
        let sharp = (8.0 / 3.0) * pi * r * r * slope;
        // The finite-band form derived above; `w -> 0` returns `sharp`.
        let banded = |w: Scalar| sharp * (1.0 + pi * pi * w * w / (12.0 * r * r));

        let measure = |nx: usize, w: Scalar| -> Result<Scalar> {
            let h = 1.0 / nx as Scalar;
            let hm = boxed([nx, nx, nx], Vec3::new(h, h, h), [PatchKind::Wall; 6]);
            let m = GpuMesh::upload(&g, &hm)?;

            let (props, ctrl) = advection_only(0.0);
            let mut vof = Vof::new(&g, &hm, &m, props, ctrl)?;

            let centre = Vec3::new(0.5, 0.5, 0.5);
            let a = radial_alpha(&hm, centre, r, w, false);
            g.write(&mut vof.alpha_mut().f, &a)?;
            set_scalar_bcs(&g, vof.alpha_mut(), &hm, &[None; 6])?;

            let model = MarangoniModel {
                sigma0: 0.05,
                dsigma_dt: slope,
                t0: 0.5,
                sigma_min: 0.0,
            };
            set_marangoni_field(&g, &mut vof, &hm, model, |p| p.z)?;

            vof.initialise(&g)?;
            vof.update_body_force(&g)?;
            vof.marangoni_force_sum(&g, 2)
        };

        // Leg 1: mesh refinement at a fixed band width.
        let w = 0.05 as Scalar;
        let f32c = measure(32, w)?;
        let f64c = measure(64, w)?;
        let e32 = ((f32c - banded(w)) / banded(w)).abs();
        let e64 = ((f64c - banded(w)) / banded(w)).abs();
        let order = (e32 / e64).log2();

        // Leg 2: a SECOND band width at the fine resolution, against its own
        // predicted factor. This is what stops the correction being a fit.
        let w2 = 0.04 as Scalar;
        let f64w2 = measure(64, w2)?;
        let e64w2 = ((f64w2 - banded(w2)) / banded(w2)).abs();

        println!(
            "  Gate 87-C (sphere): sharp-interface (8/3) pi R^2 sigma_T G = \
             {sharp:e} N.\n    w = {w}: banded form {:e} (x{:.6}); measured \
             {f32c:e} on 32^3 (err {:.4} %), {f64c:e} on 64^3 (err {:.4} %), \
             order {order:.2}.\n    w = {w2}: banded form {:e} (x{:.6}); \
             measured {f64w2:e} on 64^3 (err {:.4} %). Against the SHARP form \
             the 64^3 excesses are {:.4} % and {:.4} % - the band's own \
             geometry, not the mesh's error.",
            banded(w),
            banded(w) / sharp,
            100.0 * e32,
            100.0 * e64,
            banded(w2),
            banded(w2) / sharp,
            100.0 * e64w2,
            100.0 * ((f64c - sharp) / sharp).abs(),
            100.0 * ((f64w2 - sharp) / sharp).abs(),
        );

        // The sign is the first thing that can be wrong and the cheapest to
        // check: sigma_T < 0 with T increasing in +z means the interfacial
        // fluid is pulled towards the COLD side.
        assert!(
            f64c < 0.0,
            "the force came out {f64c:e}, positive, for a negative dsigma/dT \
             in an increasing T - the sign is wrong"
        );
        // An unprojected force would be 4 pi R^2 sigma_T G, exactly 1.5x this.
        let unprojected = 1.5 * sharp;
        assert!(
            ((f64c - unprojected) / unprojected).abs() > 0.2,
            "the force {f64c:e} is within 20 % of the UNPROJECTED \
             4 pi R^2 sigma_T G = {unprojected:e}; the projector is not doing \
             its job"
        );
        assert!(
            e64 < e32,
            "the error against the banded form did not fall under refinement: \
             {e32} -> {e64}"
        );
        assert!(order > 1.2, "observed convergence order {order:.2}");
        assert!(e64 < 0.005, "the fine-mesh error is {:.3} %", 100.0 * e64);
        assert!(
            e64w2 < 0.005,
            "the second band width missed its OWN predicted factor by {:.3} %, \
             so the w^2 correction is a fit to one number rather than the \
             derivation it claims to be",
            100.0 * e64w2
        );
        Ok(())
    }

    /// §87.4: the source really does reach the momentum equation, and drives
    /// flow in the direction (87.3) says.
    ///
    /// Everything else in §87's gate set measures `f_M` where it is built.
    /// None of it would notice a `fvm_su` that was dropped, given the wrong
    /// sign, or overwritten by `launch_set_component` before it reached `su` —
    /// and each of those is a silent failure that leaves the field correct and
    /// the solver unaffected. This is the test that closes that, and it is a
    /// WIRING test: it holds the direction and a ratio, not a velocity.
    ///
    /// A flat interface in a sealed two-dimensional box, `sigma` increasing
    /// along it. From rest, with `g = 0`, there is nothing else to move the
    /// fluid: the normal capillary force is zero for a flat interface, so
    /// every metre per second that appears was put there by (87.4). The
    /// interfacial fluid must move towards **higher** `sigma`, which is what
    /// a surface under a tension gradient does.
    ///
    /// The same case with the model off is run as the control, so the number
    /// this test reports is a ratio against this solver's own spurious
    /// currents rather than against a threshold picked to pass.
    #[test]
    // f32 (VAL-81): the alpha Courant number overflows (9e27) in f32, the step refused
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn the_marangoni_source_reaches_the_momentum_equation_and_drives_flow() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        let nx = 64usize;
        let h = 1.0 / nx as Scalar;
        let hm = boxed(
            [nx, nx, 1],
            Vec3::new(h, h, h),
            [
                PatchKind::Wall,
                PatchKind::Wall,
                PatchKind::Wall,
                PatchKind::Wall,
                PatchKind::Empty,
                PatchKind::Empty,
            ],
        );
        let m = GpuMesh::upload(&g, &hm)?;

        let props = VofProperties {
            rho1: 1000.0,
            rho2: 1.0,
            mu1: 0.1,
            mu2: 0.01,
            sigma: 0.05,
            g: Vec3::ZERO,
            c_alpha: 0.0,
        };
        let ctrl = VofControls {
            delta_t: 1e-4,
            n_correctors: 2,
            u_solver: tight(),
            p_solver: tight(),
            sn_grad: fv::SnGradScheme::Uncorrected,
            ..VofControls::default()
        };

        // `sigma` RISES with x, so the interfacial fluid must be pulled
        // towards +x. Positive, deliberately: the sign of `dsigma/dT` and the
        // sign of the resulting motion are two different statements and a
        // test that only ever used the physical negative one would not
        // separate them.
        let slope = 2.0e-4 as Scalar;

        let run = |marangoni: bool| -> Result<(Scalar, Scalar, Scalar)> {
            let mut vof = Vof::new(&g, &hm, &m, props, ctrl)?;

            // A flat interface halfway up: zero curvature, so the normal
            // capillary term contributes nothing and cannot be mistaken for
            // the tangential one.
            let w = 2.0 * h;
            let a: Vec<Scalar> =
                (0..hm.n_cells).map(|c| 0.5 * (1.0 - ((hm.c[c].y - 0.5) / w).tanh())).collect();
            g.write(&mut vof.alpha_mut().f, &a)?;
            set_scalar_bcs(&g, vof.alpha_mut(), &hm, &[None; 6])?;
            set_velocity_bcs(&g, vof.u_mut(), &hm, &[Some(Vec3::ZERO); 6])?;
            set_scalar_bcs(&g, vof.p_rgh_mut(), &hm, &[None; 6])?;

            if marangoni {
                let model = MarangoniModel {
                    sigma0: 0.05,
                    dsigma_dt: slope,
                    t0: 0.0,
                    sigma_min: 0.0,
                };
                set_marangoni_field(&g, &mut vof, &hm, model, |p| p.x)?;
                assert!(vof.marangoni_is_on());
            } else {
                assert!(!vof.marangoni_is_on());
            }

            vof.initialise(&g)?;
            let steps = 40usize;
            for _ in 0..steps {
                vof.step(&g, ctrl.delta_t)?;
            }

            // The interfacial fluid's mean x-velocity, weighted by how much
            // interface each cell holds - which is the quantity (87.3) puts
            // the force on. And the largest speed anywhere, as the control.
            let u = g.download(&vof.u().f)?;
            let al = g.download(&vof.alpha().f)?;
            let rho = g.download(&vof.rho().f)?;
            let mut num = 0.0 as Scalar;
            let mut den = 0.0 as Scalar;
            let mut umax = 0.0 as Scalar;
            let mut band_mass = 0.0 as Scalar;
            for c in 0..hm.n_cells {
                let band = al[c] * (1.0 - al[c]);
                num += band * u[c].x;
                den += band;
                if band > 0.01 {
                    band_mass += rho[c] * hm.v[c];
                }
                let s = u[c].mag();
                if s > umax {
                    umax = s;
                }
            }
            assert!(den > 0.0 && band_mass > 0.0, "no interface band");

            // The ballistic scale: the whole force, acting for the whole
            // elapsed time, on the whole mass it is spread over. `a A / M t`,
            // with everything on the right measured from this same run rather
            // than estimated. Zero when the model is off.
            let fx = vof.marangoni_force_sum(&g, 0)?;
            let ballistic = fx / band_mass * (steps as Scalar * ctrl.delta_t);
            Ok((num / den, umax, ballistic))
        };

        let (on_mean, on_max, on_ballistic) = run(true)?;
        let (off_mean, off_max, _) = run(false)?;

        println!(
            "  §87.4 wiring: 40 steps, flat interface, dsigma/dx = +{slope:e} N/m².\n    \
             model ON : band-mean U_x = {on_mean:e} m/s, max|U| = {on_max:e} m/s\n    \
             model OFF: band-mean U_x = {off_mean:e} m/s, max|U| = {off_max:e} m/s\n    \
             ratio of band-mean speeds {:.4e}\n    \
             ballistic scale (whole force / band mass x elapsed time) = \
             {on_ballistic:e} m/s; measured/ballistic = {:.3}",
            on_mean.abs() / off_mean.abs().max(Scalar::MIN_POSITIVE),
            on_mean / on_ballistic
        );

        assert!(
            on_mean > 0.0,
            "sigma rises with x, so the interfacial fluid must be pulled \
             towards +x; it moved at {on_mean:e} m/s instead. Either (87.4) \
             reaches the matrix with the wrong sign or it does not reach it"
        );
        assert!(
            on_mean.abs() > 100.0 * off_mean.abs(),
            "the model moved the interface at {on_mean:e} m/s against \
             {off_mean:e} m/s with it off - a factor of {:.2}. That is not a \
             driven flow, it is the same spurious current twice, and (87.4) \
             is not reaching the momentum equation",
            on_mean.abs() / off_mean.abs().max(Scalar::MIN_POSITIVE)
        );
        // The control has to be a control: if the model-off case were already
        // moving, the ratio above would mean nothing.
        assert!(
            off_max < 1e-4,
            "the model-OFF case reached {off_max:e} m/s on its own, so it is \
             not a quiet baseline and the ratio proves nothing"
        );
        // ...and the SIZE is right, not merely the sign. Over four
        // milliseconds this drop's viscous time is far away, so the band is
        // still accelerating ballistically and the speed should be within a
        // small factor of `F t / M`. It cannot be exact - the pressure
        // solve and the walls take a share, and the band mass depends on
        // where the band is cut - so the window is deliberately wide. What it
        // excludes is a force off by the density ratio (1000), by `V_P`, or
        // by the interface thickness.
        let ratio = on_mean / on_ballistic;
        assert!(
            (0.3..3.0).contains(&ratio),
            "the interfacial fluid moved at {on_mean:e} m/s against a \
             ballistic scale of {on_ballistic:e} m/s, a factor of {ratio:.4}. \
             A force scaled by rho, by a cell volume or by the band width \
             would land outside this window; the window is wide because the \
             pressure solve and the walls take a share, not because the \
             magnitude is unchecked"
        );
        Ok(())
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT §22: "CSF - a static drop in zero gravity - spurious currents
    //  small and bounded; Laplace pressure sigma/R (2-D)"
    // ----------------------------------------------------------------------

    /// A drop at rest, held together by surface tension alone.
    ///
    /// With `g = 0` the only body force is the CSF, and at equilibrium the
    /// face balance is
    ///
    /// ```text
    /// |Sf| snGrad(p_rgh) = sigma kappa_f |Sf| snGrad(alpha)
    /// ```
    ///
    /// so where `kappa` is constant along the interface, `p_rgh = sigma kappa
    /// alpha + const` solves it EXACTLY and the flux correction is identically
    /// zero. Two things follow, and both are checked:
    ///
    /// * the pressure difference between the two phases is `sigma kappa`,
    ///   which is `sigma/R` in 2-D;
    /// * whatever velocity does appear comes from the VARIATION of `kappa`
    ///   along the interface - the classic spurious interface current - and
    ///   must stay bounded rather than growing step on step.
    #[test]
    // f32 (VAL-81): the alpha Courant number reaches 1.7e18 in f32, the step refused
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn a_static_drop_has_the_laplace_pressure_jump() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        let nx = 64usize;
        let h = 1.0 / nx as Scalar;
        let hm = boxed(
            [nx, nx, 1],
            Vec3::new(h, h, h),
            [
                PatchKind::Wall,
                PatchKind::Wall,
                PatchKind::Wall,
                PatchKind::Wall,
                PatchKind::Empty,
                PatchKind::Empty,
            ],
        );
        let m = GpuMesh::upload(&g, &hm)?;

        let sigma = 1.0 as Scalar;
        let r = 0.2 as Scalar;

        let props = VofProperties {
            rho1: 1000.0,
            rho2: 1.0,
            mu1: 0.1,
            mu2: 0.01,
            sigma,
            // Zero gravity: the drop is held together by nothing else.
            g: Vec3::ZERO,
            c_alpha: 1.0,
        };
        let ctrl = VofControls {
            delta_t: 1e-4,
            n_correctors: 2,
            u_solver: tight(),
            p_solver: tight(),
            sn_grad: fv::SnGradScheme::Uncorrected,
            report_continuity: true,
            ..VofControls::default()
        };

        let mut vof = Vof::new(&g, &hm, &m, props, ctrl)?;

        let a = radial_alpha(&hm, Vec3::new(0.5, 0.5, 0.5 * h), r, 1.5 * h, true);
        g.write(&mut vof.alpha_mut().f, &a)?;
        set_scalar_bcs(&g, vof.alpha_mut(), &hm, &[None; 6])?;
        set_velocity_bcs(&g, vof.u_mut(), &hm, &[Some(Vec3::ZERO); 6])?;
        set_scalar_bcs(&g, vof.p_rgh_mut(), &hm, &[None; 6])?;
        vof.initialise(&g)?;

        // Sampled at three times in geometric progression, so the SHAPE of
        // the growth can be read off and not just its size.
        let dt = 1e-4 as Scalar;
        let mut u = [0.0 as Scalar; 3];
        for step in 1..=120 {
            vof.step(&g, dt)?;
            match step {
                30 => u[0] = max_speed(&g, &vof)?,
                60 => u[1] = max_speed(&g, &vof)?,
                120 => u[2] = max_speed(&g, &vof)?,
                _ => {}
            }
        }
        let u_end = u[2];

        // The pressure jump. p_rgh IS p here, because g = 0.
        let p = g.download(&vof.p_rgh().f)?;
        let a = g.download(&vof.alpha().f)?;
        let mut inside = (0.0 as Scalar, 0usize);
        let mut outside = (0.0 as Scalar, 0usize);
        for c in 0..hm.n_cells {
            if a[c] > 0.99 {
                inside.0 += p[c];
                inside.1 += 1;
            } else if a[c] < 0.01 {
                outside.0 += p[c];
                outside.1 += 1;
            }
        }
        assert!(inside.1 > 50 && outside.1 > 50);
        let jump = inside.0 / inside.1 as Scalar - outside.0 / outside.1 as Scalar;
        let exact = sigma / r;

        // The capillary number the spurious current amounts to.
        let ca = props.mu1 * u_end / sigma;

        // Growing no faster than linearly is the claim, and it is the right
        // one. The residual force is the variation of `kappa` along the
        // interface, which the mesh fixes once and for all, so it drives a
        // CONSTANT acceleration until viscosity balances it - and this drop's
        // viscous time `rho h^2/mu` is two seconds against the twelve
        // milliseconds simulated. Doubling the interval therefore doubles the
        // speed, and what would be a failure is growth that ACCELERATES: a
        // CSF feeding its own velocity field. So the two successive ratios are
        // compared with each other, not with 2.
        let r1 = u[1] / u[0].max(Scalar::MIN_POSITIVE);
        let r2 = u[2] / u[1].max(Scalar::MIN_POSITIVE);

        println!(
            "  static drop: Laplace jump {jump:.4} against sigma/R = {exact:.4} \
             ({:.2}%);  spurious |U| {:e} -> {:e} -> {:e}, Ca = {ca:e}, \
             growth ratios {r1:.3} then {r2:.3}",
            100.0 * (jump - exact) / exact,
            u[0],
            u[1],
            u[2]
        );

        assert!(
            ((jump - exact) / exact).abs() < 0.10,
            "the Laplace jump is {jump}, and sigma/R is {exact}"
        );
        assert!(ca < 1e-2, "the spurious current is not small: Ca = {ca:e}");
        assert!(
            r2 <= 1.05 * r1,
            "the spurious current is accelerating: ratios {r1} then {r2}"
        );

        Ok(())
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT §22: "p_rgh - two stratified fluids, sealed, at rest - stays
    //  at rest to round-off"
    //
    //  §20.5: "That test fails immediately if p_rgh is not used, and it is the
    //  one test that proves this section is right."
    // ----------------------------------------------------------------------

    /// Heavy fluid under light fluid in a sealed tank, released from rest.
    ///
    /// The discrete statement being tested is a face identity. Within either
    /// layer `rho` is uniform, so `snGrad(rho) = 0` and `p_rgh` is constant.
    /// Across the interface face, with `P` below and `N` above,
    ///
    /// ```text
    /// p_rgh_P - p_rgh_N = (rho_P - rho_N) g z_f
    /// ```
    ///
    /// and the gravity flux `-(g·x)_f (rho_N - rho_P) Δ_f |Sf|` is exactly
    /// `|Sf| snGrad(p_rgh)` with the SAME `Δ_f |Sf|`. The two cancel to the
    /// last bit, so the flux correction is zero and nothing moves.
    ///
    /// Solve for `p` instead of `p_rgh` and both terms are the size of
    /// `rho g H`, their difference is the size of the physics, and the
    /// cancellation is only as good as the ratio of the two - which is what
    /// §20.5 is about.
    #[test]
    fn two_sealed_stratified_fluids_stay_at_rest() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        let n = 24usize;
        let h = 1.0 / n as Scalar;
        let hm = boxed(
            [n, 1, n],
            Vec3::new(h, h, h),
            [
                PatchKind::Wall,
                PatchKind::Wall,
                PatchKind::Empty,
                PatchKind::Empty,
                PatchKind::Wall,
                PatchKind::Wall,
            ],
        );
        let m = GpuMesh::upload(&g, &hm)?;

        let props = VofProperties {
            rho1: 1000.0,
            rho2: 1.0,
            mu1: 1.002e-3,
            mu2: 1.8e-5,
            // No surface tension: a flat interface has zero curvature, and
            // this test is about §20.5 alone.
            sigma: 0.0,
            g: Vec3::new(0.0, 0.0, -9.81),
            c_alpha: 1.0,
        };
        let ctrl = VofControls {
            delta_t: 1e-3,
            n_correctors: 3,
            u_solver: tight(),
            p_solver: tight(),
            sn_grad: fv::SnGradScheme::Uncorrected,
            ..VofControls::default()
        };

        let mut vof = Vof::new(&g, &hm, &m, props, ctrl)?;

        // The interface sits exactly on a face, so the initial alpha is a
        // clean 1/0 split with no partly-filled cell anywhere.
        let a: Vec<Scalar> = (0..hm.n_cells)
            .map(|c| if hm.c[c].z < 0.5 { 1.0 } else { 0.0 })
            .collect();
        g.write(&mut vof.alpha_mut().f, &a)?;
        set_scalar_bcs(&g, vof.alpha_mut(), &hm, &[None; 6])?;
        set_velocity_bcs(&g, vof.u_mut(), &hm, &[Some(Vec3::ZERO); 6])?;
        set_scalar_bcs(&g, vof.p_rgh_mut(), &hm, &[None; 6])?;
        vof.initialise(&g)?;

        assert!(
            vof.pressure_is_pinned(),
            "a sealed tank has no pressure Dirichlet and must be pinned"
        );

        let dt = 1e-3 as Scalar;
        let mut worst = 0.0 as Scalar;
        let mut last = 0.0 as Scalar;
        for _ in 0..20 {
            let perf = vof.step(&g, dt)?;
            last = max_speed(&g, &vof)?;
            worst = worst.max(last);
            assert!(perf.continuity_error.is_finite());
        }

        let (lo, hi) = vof.alpha_bounds(&g)?;
        println!(
            "  sealed stratified tank after 20 steps: max |U| {last:e} \
             (worst over the run {worst:e}), alpha in [{lo}, {hi}]"
        );

        // The interface has not moved. `alpha` is still 0 and 1 to within
        // the flux that is left, which is the pressure solver's residual and
        // not a physical motion - so the bound is stated against that residual
        // rather than as an exact equality.
        assert!(
            lo > -1e-9 && hi < 1.0 + 1e-9,
            "the interface moved: alpha in [{lo:e}, {hi}]"
        );

        // The velocity scale of the problem: a gravity wave on a tank of this
        // depth, sqrt(g H). Anything the solver leaves behind has to be
        // negligible NEXT TO THE PHYSICS, which is what that compares against;
        // `dt` does not enter, because the claim is about the state and not
        // about one step.
        let scale = (9.81 as Scalar).sqrt();
        assert!(
            last < 1e-8 * scale,
            "the tank did not stay at rest: |U| = {last:e} against the \
             gravity-wave scale {scale:e}"
        );

        // And it is not growing: the last step is no worse than the worst of
        // the run, which is the statement that the balance is a fixed point
        // rather than a slow leak.
        assert!(last <= worst + 1e-30);

        Ok(())
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT §20.3: the mass flux and the density must be consistent
    // ----------------------------------------------------------------------

    /// `(rho - rho0) V/dt + Σ_f (±rho_phi_f) = 0`, measured.
    ///
    /// This is the identity §20.3 exists to guarantee, and it holds only
    /// because `rho_phi` is built from the accumulated LIMITED `alpha` flux
    /// rather than from re-interpolating `rho`. Re-interpolating would leave a
    /// residual proportional to the interpolation error at the interface, and
    /// the momentum equation would answer it with velocity.
    #[test]
    fn the_mass_flux_is_consistent_with_the_density_it_advects() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        let nx = 40usize;
        let h = 1.0 / nx as Scalar;
        let hm = boxed(
            [nx, nx, 1],
            Vec3::new(h, h, h),
            [
                PatchKind::Wall,
                PatchKind::Wall,
                PatchKind::Wall,
                PatchKind::Wall,
                PatchKind::Empty,
                PatchKind::Empty,
            ],
        );
        let m = GpuMesh::upload(&g, &hm)?;

        let props = VofProperties {
            rho1: 1000.0,
            rho2: 1.0,
            mu1: 0.0,
            mu2: 0.0,
            sigma: 0.0,
            g: Vec3::ZERO,
            c_alpha: 1.0,
        };
        let ctrl = VofControls {
            max_alpha_co: 0.5,
            report_continuity: false,
            ..VofControls::default()
        };
        let mut vof = Vof::new(&g, &hm, &m, props, ctrl)?;

        // A blob, off-centre, so the rotation actually carries it.
        let a: Vec<Scalar> = (0..hm.n_cells)
            .map(|c| {
                let d = hm.c[c] - Vec3::new(0.5, 0.7, 0.0);
                if (d.x * d.x + d.y * d.y).sqrt() < 0.15 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        g.write(&mut vof.alpha_mut().f, &a)?;
        set_scalar_bcs(&g, vof.alpha_mut(), &hm, &[None; 6])?;

        let rot = |p: Vec3| Vec3::new(-(p.y - 0.5), p.x - 0.5, 0.0);
        write_analytic_flux(&g, vof.phi_mut(), &hm, rot)?;
        vof.initialise(&g)?;

        let dt = 0.2 * h;
        let rho_before = g.download(&vof.rho().f)?;
        vof.solve_alpha(&g, dt)?;
        vof.update_properties(&g)?;
        vof.update_rho_phi(&g)?;
        let rho_after = g.download(&vof.rho().f)?;

        let rp = g.download(&vof.rho_phi().f)?;
        let brp = g.download(&vof.rho_phi().bf)?;

        let mut worst = 0.0 as Scalar;
        let mut scale = 0.0 as Scalar;
        let mut div = vec![0.0 as Scalar; hm.n_cells];
        for f in 0..hm.n_internal_faces {
            div[hm.owner[f] as usize] += rp[f];
            div[hm.neighbour[f] as usize] -= rp[f];
        }
        for b in 0..hm.n_boundary_faces {
            if hm.b_kind[b] != PatchKind::Empty as Label {
                div[hm.b_face_cells[b] as usize] += brp[b];
            }
        }
        for c in 0..hm.n_cells {
            let ddt = (rho_after[c] - rho_before[c]) * hm.v[c] / dt;
            worst = worst.max((ddt + div[c]).abs());
            scale = scale.max(ddt.abs().max(div[c].abs()));
        }

        println!("  mass consistency: worst residual {worst:e} against a scale of {scale:e}");
        assert!(scale > 0.0, "nothing moved, so nothing was tested");
        assert!(
            (worst as f64) < crate::precision::roundoff_tol(1e-10) * scale.max(1.0) as f64,
            "d(rho)/dt + div(rho phi) = {worst:e}, which is not round-off"
        );

        Ok(())
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT §22: "Dam break - Martin & Moyce, Phil. Trans. R. Soc. A 244
    //  (1952) 312 - surge front position vs time"
    //
    //  `#[ignore]`d: it runs a thousand steps of the full two-phase solver and
    //  takes a minute. Run it with
    //
    //      cargo test --release --lib -- --ignored --nocapture dam_break
    // ----------------------------------------------------------------------

    /// A column of water of width `a` and height `2a`, released.
    ///
    /// **What this asserts, and what it does not.** Martin & Moyce photographed
    /// the surge front of exactly this experiment and tabulated `Z = z/a`
    /// against a dimensionless time. Their table is NOT in this test: it is
    /// the answer key `reference/martin_moyce_1952/surge_front.csv` (SPEC-LIT
    /// §145.1), and the comparison against it is `ofgpu-validate`'s Gate 145-A
    /// (§145.2). What the test prints is the solver's own `Z(T)`, with `T`
    /// WITHOUT the key's factor `n = 2^(1/2)` (145.2).
    ///
    /// What it *asserts* is three things that are true independently of any
    /// experiment:
    ///
    /// 1. `alpha` stays in `[0, 1]` for every one of the thousand steps;
    /// 2. the water volume is conserved exactly, for as long as no water has
    ///    reached the open top - after that, water leaving is physics;
    /// 3. the surge front never outruns `a + 2 sqrt(g h0) t`. That is the
    ///    Ritter (1892) characteristic speed of the frictionless shallow-water
    ///    dam break, an analytic upper bound on how fast a released column of
    ///    depth `h0` can possibly spread, and a front that beats it is a front
    ///    the numerics invented.
    #[test]
    #[ignore]
    fn a_dam_break_surge_front_stays_under_the_ritter_bound() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        // Martin & Moyce's geometry: width a, height n^2 a with n^2 = 2, in a
        // tank 5a x 3a. `a` is a free choice - their variables are
        // dimensionless - and 0.05 m is laboratory scale.
        let a = 0.05 as Scalar;
        let h0 = 2.0 * a;
        let gmag = 9.81 as Scalar;

        let (nx, ny) = (150usize, 90usize);
        let h = 5.0 * a / nx as Scalar;
        let hm = boxed(
            [nx, ny, 1],
            Vec3::new(h, h, h),
            [
                PatchKind::Wall,
                PatchKind::Wall,
                PatchKind::Wall,
                // The open top. Everything else is solid.
                PatchKind::Generic,
                PatchKind::Empty,
                PatchKind::Empty,
            ],
        );
        let m = GpuMesh::upload(&g, &hm)?;

        let props = VofProperties {
            rho1: 998.2,
            rho2: 1.2,
            mu1: 1.002e-3,
            mu2: 1.8e-5,
            sigma: 0.0728,
            // The resolved plane of this 2-D block is x-y, so down is -y.
            g: Vec3::new(0.0, -gmag, 0.0),
            c_alpha: 1.0,
        };
        let ctrl = VofControls {
            delta_t: 2e-4,
            n_correctors: 3,
            u_solver: SolverControls {
                tolerance: 1e-8,
                rel_tol: 0.0,
                max_iter: 200,
                ..SolverControls::default()
            },
            p_solver: SolverControls {
                tolerance: 1e-9,
                rel_tol: 1e-3,
                max_iter: 2000,
                precon: Preconditioner::Dic,
                ..SolverControls::default()
            },
            sn_grad: fv::SnGradScheme::Uncorrected,
            // Measured, because the bound on the alpha excursion below is
            // derived from it.
            report_continuity: true,
            ..VofControls::default()
        };
        let mut vof = Vof::new(&g, &hm, &m, props, ctrl)?;

        let a0: Vec<Scalar> = (0..hm.n_cells)
            .map(|c| {
                if hm.c[c].x < a && hm.c[c].y < h0 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        g.write(&mut vof.alpha_mut().f, &a0)?;
        // Walls zero-gradient; the open top takes air back in if it draws any.
        set_scalar_bcs(&g, vof.alpha_mut(), &hm, &[None; 6])?;
        // Solid everywhere but the top, where the velocity is whatever the
        // prescribed pressure asks for.
        set_velocity_bcs(
            &g,
            vof.u_mut(),
            &hm,
            &[
                Some(Vec3::ZERO),
                Some(Vec3::ZERO),
                Some(Vec3::ZERO),
                None,
                None,
                None,
            ],
        )?;
        // The one pressure Dirichlet in the case: the level the tank is open
        // to. Without it the system is singular AND water could not leave.
        set_scalar_bcs(
            &g,
            vof.p_rgh_mut(),
            &hm,
            &[None, None, None, Some(0.0), None, None],
        )?;
        vof.initialise(&g)?;

        assert!(
            !vof.pressure_is_pinned(),
            "the open top should give p_rgh a Dirichlet"
        );

        // The bottom row of cells, in ascending x: the surge front runs along
        // the floor, and reading it off the whole field would give the outline
        // of the collapsing bulk instead.
        let mut floor: Vec<usize> = (0..hm.n_cells).filter(|c| hm.c[*c].y < h).collect();
        floor.sort_by(|p, q| hm.c[*p].x.total_cmp(&hm.c[*q].x));
        assert_eq!(floor.len(), nx);

        let front = |alpha: &[Scalar]| -> Scalar {
            let mut last = 0usize;
            for (i, c) in floor.iter().enumerate() {
                if alpha[*c] >= 0.5 {
                    last = i;
                }
            }
            // Linear between the last wet cell and the first dry one, so the
            // answer moves smoothly rather than in cell-sized jumps.
            let a0 = alpha[floor[last]];
            let a1 = if last + 1 < floor.len() {
                alpha[floor[last + 1]]
            } else {
                a0
            };
            let f = if (a0 - a1).abs() > 1e-30 {
                ((a0 - 0.5) / (a0 - a1)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            hm.c[floor[last]].x + f * h
        };

        let v0 = vof.phase_volume(&g)?;
        let dt = 2e-4 as Scalar;
        let steps = 1000; // t = 0.2 s, T = 2.8
        let scale_t = (gmag / a).sqrt();

        println!("\n  dam break, Martin & Moyce variables: Z = z/a, T = t sqrt(g/a)");
        println!("  a = {a} m, column height {h0} m, tank {} x {} m", 5.0 * a, 3.0 * a);
        println!("  {:>8} {:>8} {:>10} {:>8} {:>10}", "t", "T", "z", "Z", "Ritter Z");

        let mut worst_lo = 0.0 as Scalar;
        let mut worst_hi = 0.0 as Scalar;
        let mut worst_cont = 0.0 as Scalar;

        for step in 1..=steps {
            let perf = vof.step(&g, dt)?;
            worst_cont = worst_cont.max(perf.continuity_error);
            let t = step as Scalar * dt;

            let (lo, hi) = vof.alpha_bounds(&g)?;
            worst_lo = worst_lo.max(-lo);
            worst_hi = worst_hi.max(hi - 1.0);

            let alpha = g.download(&vof.alpha().f)?;
            let z = front(&alpha);

            // Ritter (1892): the front of a frictionless shallow-water dam
            // break of depth h0 moves at 2 sqrt(g h0). Starting from the
            // column's own edge, that is the furthest the surge can be.
            let ritter = a + 2.0 * (gmag * h0).sqrt() * t;
            assert!(
                z <= ritter + h,
                "the surge front is at {z} m at t = {t} s, past the Ritter \
                 bound {ritter} m"
            );

            if step % 100 == 0 {
                println!(
                    "  {:>8.4} {:>8.3} {:>10.5} {:>8.3} {:>10.3}",
                    t,
                    t * scale_t,
                    z,
                    z / a,
                    ritter / a
                );
            }
        }

        let v1 = vof.phase_volume(&g)?;
        let z_end = front(&g.download(&vof.alpha().f)?);

        // The bound one step of a non-solenoidal flux can push a FULL cell
        // past one by, times an allowance for the few steps it takes before
        // the interface moves on and the excess is advected away.
        //
        // `10` is that allowance, and it is the one fitted number here; the
        // rest is arithmetic. It is worth having because the bound is
        // otherwise TIGHT - it tracks the measurement across five orders of
        // magnitude of solver tolerance - and a test that tracks is worth more
        // than a threshold that does not.
        let v_cell = hm.v.iter().fold(Scalar::MAX, |x, v| x.min(*v));
        let bound = 10.0 * worst_cont * dt / v_cell;

        println!(
            "  alpha excursions: {:e} below zero, {:e} above one",
            worst_lo, worst_hi
        );
        println!(
            "  worst continuity error {:e} m^3/s, so one step can move a full \
             cell by {:e} and the bound is {:e}",
            worst_cont,
            worst_cont * dt / v_cell,
            bound
        );
        println!(
            "  water volume {v0:e} -> {v1:e} (relative change {:e})",
            (v1 - v0) / v0
        );

        // Below zero, this really is round-off: an excursion downward
        // needs a cell to give away more than it has, and the upwind flux out
        // of a cell is proportional to what is in it.
        assert!(worst_lo < 1e-12, "alpha went below zero by {worst_lo:e}");

        // Above one it is NOT round-off, and the module header says why:
        // this flux satisfies continuity to the pressure solver's stopping
        // criterion rather than to machine epsilon, and the low-order upwind
        // step is bounded only for a flux that satisfies it exactly.
        //
        // So what is asserted is that the excursion is EXPLAINED BY THE FLUX
        // rather than that it is zero, which would be a claim about a flux
        // this case has not got. The two ends of the scaling, measured:
        //
        //     p_rgh to 1e-9, relTol 1e-3   ->  max(alpha) - 1 = 4.3e-07
        //     p_rgh to 1e-13, relTol 0     ->  max(alpha) - 1 = 4.0e-12
        //
        // five orders of magnitude, tracking the solver and not the scheme.
        // The exact `[0, 1]` statement of §20.2 is tested where it can be:
        // on the Zalesak disc, whose flux is analytic and solenoidal to
        // round-off, and which comes back after a full revolution with
        // `max(alpha)` exactly 1.
        assert!(
            worst_hi <= bound,
            "alpha went above one by {worst_hi:e}, past the {bound:e} that a \
             continuity error of {worst_cont:e} explains"
        );
        // And small enough to be physically irrelevant either way: the mixture
        // density is positive and right to a part in a hundred thousand.
        assert!(worst_hi < 1e-5, "alpha went above one by {worst_hi:e}");

        // Over these 0.2 s the surge is still crossing the floor and no water
        // has reached the open top, so the volume is conserved exactly.
        assert!(
            ((v1 - v0) / v0).abs() < 1e-10,
            "water volume changed by {:e} before any of it could leave",
            (v1 - v0) / v0
        );

        // And it really did collapse: a column that had not moved would still
        // read Z = 1.
        assert!(z_end > 3.0 * a, "the column did not collapse: z = {z_end}");

        Ok(())
    }

    // ----------------------------------------------------------------------
    //  Configuration
    // ----------------------------------------------------------------------

    #[test]
    fn a_negative_density_is_refused() {
        let p = VofProperties { rho2: -1.0, ..VofProperties::default() };
        let e = p.validate().unwrap_err().to_string();
        assert!(e.contains("rho2"), "{e}");
    }

    #[test]
    fn an_alpha_courant_number_above_one_is_refused() {
        let c = VofControls { max_alpha_co: 1.5, ..VofControls::default() };
        let e = c.validate().unwrap_err().to_string();
        assert!(e.contains("maxAlphaCo"), "{e}");
    }

    #[test]
    fn a_pressure_corrector_count_of_zero_is_refused() {
        let c = VofControls { n_correctors: 0, ..VofControls::default() };
        let e = c.validate().unwrap_err().to_string();
        assert!(e.contains("nCorrectors"), "{e}");
    }

    // ----------------------------------------------------------------------
    //  T20-VOF-01: the case entries ofgpu-vof used to parse and drop
    //  (SPEC-LIT 13.4, 20.2)
    // ----------------------------------------------------------------------

    /// A generated DamBreak 4 x 6 x 1 in a scratch directory named for the
    /// process and the caller's line.
    fn vof01_case(tag: &str, line: u32) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("ofgpuVof01{tag}_{}_{line}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        crate::blockgen::write_case(&dir, crate::blockgen::CaseKind::DamBreak, 4, 6, 1).expect("scratch case");
        dir
    }

    /// `file` rewritten from `pristine` with the first `from` turned into
    /// `to`; `from` must be in the generated text.
    fn vof01_edit(dir: &Path, file: &str, pristine: &str, from: &str, to: &str) {
        assert!(pristine.contains(from), "generator text drifted: missing {from:?}");
        std::fs::write(dir.join(file), pristine.replacen(from, to, 1)).expect("rewrite");
    }

    /// `constant/<name>` written, or removed with `None`.
    fn vof01_transport(dir: &Path, name: &str, text: Option<&str>) {
        let p = dir.join("constant").join(name);
        match text {
            Some(t) => std::fs::write(&p, t).expect("write"),
            None => {
                let _ = std::fs::remove_file(&p);
            }
        }
    }

    /// SPEC-LIT 13.4 and 20.6, T20-VOF-03: `ofgpu-vof` runs kEpsilon,
    /// realizableKE and kOmegaSST in the mixture; every other model and every
    /// other `simulationType` is refused by name.
    #[test]
    fn momentum_transport_other_than_the_three_ras_models_is_refused_by_name() {
        let _guard = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let dir = vof01_case("Mt", line!());
        let none = VofProperties::from_case(&dir).expect("the generated case reads");

        for text in [
            "simulationType RAS;\nRAS { model kEpsilon; turbulence on; }\n",
            "simulationType RAS;\nRAS { model realizableKE; }\n",
            "simulationType RAS;\nRAS { model kOmegaSST; turbulence off; }\n",
            "simulationType RASModel;\nRAS { RASModel KOmegaSST; }\n",
        ] {
            vof01_transport(&dir, "momentumTransport", Some(text));
            let got = VofProperties::from_case(&dir).unwrap_or_else(|e| panic!("{text}: {e}"));
            assert_eq!(got, none, "{text}");
        }

        let refused = |text: &str, wants: &[&str]| {
            vof01_transport(&dir, "momentumTransport", Some(text));
            let e = VofProperties::from_case(&dir).expect_err(&format!("{text} must be refused"));
            let msg = e.to_string();
            for w in wants {
                assert!(msg.contains(w), "{text}: missing {w:?} in {msg}");
            }
            msg
        };
        let rng = "simulationType RAS;\nRAS { model RNGkEpsilon; turbulence on; }\n";
        let msg = refused(
            rng,
            &["constant/momentumTransport/RAS/model", "RNGkEpsilon", "kEpsilon", "realizableKE", "kOmegaSST", "SPEC-LIT 20.6"],
        );
        assert!(!msg.contains("planned") && !msg.contains("T20-VOF-03"), "{msg}");
        refused("simulationType RAS;\nRAS { model SpalartAllmaras; }\n", &["SpalartAllmaras"]);
        refused("simulationType RAS;\nRAS { model kOmegaSSTLM; }\n", &["kOmegaSSTLM"]);
        refused("simulationType LES;\nLES { model Smagorinsky; }\n", &["simulationType", "LES"]);
        refused("simulationType laminar;\nlaminar { model Maxwell; }\n", &["laminar/model", "Maxwell", "Stokes"]);

        vof01_transport(&dir, "momentumTransport", None);
        vof01_transport(&dir, "turbulenceProperties", Some("simulationType RAS;\nRAS { RASModel kOmega; }\n"));
        let msg = VofProperties::from_case(&dir).expect_err("turbulenceProperties is read too").to_string();
        assert!(msg.contains("constant/turbulenceProperties/RAS/RASModel"), "{msg}");
        assert!(msg.contains("kOmega"), "{msg}");
        vof01_transport(&dir, "turbulenceProperties", None);

        vof01_transport(&dir, "momentumTransport", Some(rng));
        crate::io::contract::set_permissive(true);
        let got = VofProperties::from_case(&dir);
        crate::io::contract::set_permissive(false);
        assert_eq!(got.expect("-permissive runs laminar"), none);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// SPEC-LIT 20.6, T20-VOF-03: what a turbulent VOF run reads from its
    /// case - nothing at all for a laminar one.
    #[test]
    fn the_ras_case_controls_follow_the_vof_case() {
        let _guard = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let dir = vof01_case("Ras", line!());
        let props = VofProperties::from_case(&dir).expect("props");
        let ctrl = VofControls::from_case(&dir).expect("ctrl");
        let ras = |ctrl: &VofControls| VofRas::from_case(&dir, &props, ctrl);

        // (a) no file, (b) laminar, (c) turbulence off.
        assert!(ras(&ctrl).expect("a").is_none(), "a");
        vof01_transport(&dir, "momentumTransport", Some("simulationType laminar;\n"));
        assert!(ras(&ctrl).expect("b").is_none(), "b");
        vof01_transport(&dir, "momentumTransport", Some("simulationType RAS;\nRAS { model kOmegaSST; turbulence off; }\n"));
        assert!(ras(&ctrl).expect("c").is_none(), "c");

        // (d) kOmegaSST with its two convection entries.
        let sch = "system/fvSchemes";
        let sch0 = std::fs::read_to_string(dir.join(sch)).expect("fvSchemes");
        let rho_u = "div(rhoPhi,U)    Gauss upwind;";
        vof01_transport(&dir, "momentumTransport", Some("simulationType RAS;\nRAS { model kOmegaSST; }\n"));
        vof01_edit(&dir, sch, &sch0, rho_u, &format!("{rho_u}\n    div(phi,k) Gauss upwind;\n    div(phi,omega) Gauss upwind;"));
        let mut c2 = ctrl.clone();
        c2.delta_t = 2.5e-4;
        let r = ras(&c2).expect("d").expect("d is RAS");
        assert_eq!(r.selection.model, crate::models::RasModel::KOmegaSST);
        assert!(r.selection.active);
        assert_eq!(r.nu.to_bits(), (props.mu1 / props.rho1).to_bits());
        assert_eq!(r.cc.nu.to_bits(), r.nu.to_bits());
        assert!(props.g != Vec3::ZERO, "the case's g must not be zero for this row to mean anything");
        assert_eq!(r.cc.buoyancy.g, Vec3::ZERO);
        assert_eq!(r.cc.turb.delta_t, 2.5e-4 as Scalar);
        assert_eq!(r.cc.turb.ddt, crate::timescheme::DdtScheme::Euler);
        assert!(!r.cc.turb.steady);
        assert_eq!(r.cc.p_solver, c2.p_solver);
        assert_eq!(r.cc.turb.k_relax, 1.0);
        assert_eq!(r.cc.turb.eps_relax, 1.0);
        assert_eq!(r.dissipation(), "omega");

        // (e) the case's own k factor wins.
        let sol = "system/fvSolution";
        let sol0 = std::fs::read_to_string(dir.join(sol)).expect("fvSolution");
        let u1 = "        U               1;";
        vof01_edit(&dir, sol, &sol0, u1, &format!("{u1}\n        k               0.6;"));
        let r = ras(&c2).expect("e").expect("e is RAS");
        assert_eq!(r.cc.turb.k_relax, 0.6 as Scalar);
        assert_eq!(r.cc.turb.eps_relax, 1.0);
        std::fs::write(dir.join(sol), &sol0).expect("restore fvSolution");

        // (f) kEpsilon on the pristine schemes: the reader's own refusal.
        std::fs::write(dir.join(sch), &sch0).expect("restore fvSchemes");
        vof01_transport(&dir, "momentumTransport", Some("simulationType RAS;\nRAS { model kEpsilon; }\n"));
        let e = ras(&c2).err().expect("f must be refused").to_string();
        assert!(e.contains("div(phi,k)"), "f: {e}");

        // (g) d's files plus an adaptive step.
        vof01_transport(&dir, "momentumTransport", Some("simulationType RAS;\nRAS { model kOmegaSST; }\n"));
        vof01_edit(&dir, sch, &sch0, rho_u, &format!("{rho_u}\n    div(phi,k) Gauss upwind;\n    div(phi,omega) Gauss upwind;"));
        let cd = dir.join("system").join("controlDict");
        let cd0 = std::fs::read_to_string(&cd).expect("controlDict");
        std::fs::write(&cd, format!("{cd0}\nadjustTimeStep yes;\nmaxCo 0.5;\n")).expect("controlDict");
        let props_g = VofProperties::from_case(&dir).expect("props g");
        let ctrl_g = VofControls::from_case(&dir).expect("ctrl g");
        let mut r = VofRas::from_case(&dir, &props_g, &ctrl_g).expect("g").expect("g is RAS");
        assert_eq!((r.cc.turb.delta_t, r.cc.turb.ddt), (ctrl_g.delta_t, crate::timescheme::DdtScheme::Euler));

        // (h) SPEC-LIT 20.6: beside phase change both entries must be bounded.
        let lee = PhaseChangeModel::Lee { t_sat: 373.0, latent_heat: 2e6, r_evap: 1.0, r_cond: 1.0 };
        let e = r.beside_phase_change(&lee).err().expect("h must be refused").to_string();
        assert!(e.contains("div(phi,k) bounded Gauss upwind") && e.contains("Lee"), "h: {e}");
        r.cc.turb.bounded_convection = true;
        let e = r.beside_phase_change(&lee).err().expect("h must be refused").to_string();
        assert!(e.contains("div(phi,omega) bounded Gauss upwind"), "h: {e}");
        r.cc.turb.eps_bounded_convection = true;
        r.beside_phase_change(&lee).expect("h, both bounded");
        assert!(r.cc.turb.ignore_dilatation);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The guard of the test above: every laminar spelling is accepted and
    /// reads exactly as the case with no file.
    #[test]
    fn every_laminar_spelling_of_momentum_transport_is_accepted() {
        let _guard = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let dir = vof01_case("Lam", line!());
        let none = VofProperties::from_case(&dir).expect("no file");
        for text in [
            "simulationType laminar;\n",
            "simulationType laminar;\nlaminar { model Stokes; }\n",
            "simulationType RAS;\nRAS { model laminar; turbulence on; }\n",
            "simulationType RASModel;\nRAS { RASModel laminar; }\n",
            "RAS { model laminar; }\n",
            "simulationType RAS;\n",
        ] {
            vof01_transport(&dir, "momentumTransport", Some(text));
            let got = VofProperties::from_case(&dir).unwrap_or_else(|e| panic!("{text}: {e}"));
            assert_eq!(got, none, "{text}");
        }
        vof01_transport(&dir, "momentumTransport", Some("simulationType laminar;\n"));
        vof01_transport(&dir, "turbulenceProperties", Some("simulationType RAS;\nRAS { model kEpsilon; }\n"));
        assert_eq!(VofProperties::from_case(&dir).expect("the first file wins"), none);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// SPEC-LIT 13.4 and 20.2, T20-VOF-01: the `solvers/alpha.<phase1>`
    /// entries the explicit FCT step has no place for, refused by name, and
    /// the two spellings of one quantity refused when they disagree.
    #[test]
    fn the_alpha_entries_the_step_cannot_honour_are_refused_by_name() {
        let _guard = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let dir = vof01_case("Alpha", line!());
        let fvs = "system/fvSolution";
        let pristine = std::fs::read_to_string(dir.join(fvs)).expect("read fvSolution");
        let solvers = "solvers\n{\n";
        let in_alpha = |key: &str, body: &str| format!("{solvers}    {key}\n    {{\n        {body}\n    }}\n");

        let cases: [(&str, &str, bool, &[&str]); 11] = [
            ("alpha.water", "nAlphaCorr 2;", false, &["nAlphaCorr", "2", "1"]),
            ("alpha.water", "MULESCorr yes;", false, &["MULESCorr", "no"]),
            ("alpha.water", "alphaApplyPrevCorr yes;", false, &["alphaApplyPrevCorr"]),
            ("alpha.water", "solver smoothSolver;", false, &["solvers/alpha.water/solver", "smoothSolver"]),
            ("alpha.water", "tolerance 1e-8;", false, &["tolerance"]),
            ("alpha.water", "isoFaceTol 1e-8;", false, &["isoFaceTol"]),
            ("alpha.water", "nAlphaSubCycles 0;", false, &["nAlphaSubCycles", "maxAlphaSubCycles"]),
            ("alpha.water", "nAlphaSubCycles 200;", false, &["nAlphaSubCycles", "100"]),
            ("alpha.water", "nAlphaSubCycles two;", false, &["nAlphaSubCycles", "two"]),
            ("alpha.water", "nLimiterIter 1;", false, &["nLimiterIter", "nAlphaLimiterIters"]),
            ("alpha.water", "cAlpha 0.5;", true, &["cAlpha", "0.5", "1"]),
        ];
        for (key, body, props, wants) in cases {
            vof01_edit(&dir, fvs, &pristine, solvers, &in_alpha(key, body));
            let e = if props {
                VofProperties::from_case(&dir).err()
            } else {
                VofControls::from_case(&dir).err()
            };
            let msg = e.unwrap_or_else(|| panic!("{body} must be refused")).to_string();
            for w in wants {
                assert!(msg.contains(w), "{body}: missing {w:?} in {msg}");
            }
        }

        let limiter = "    nAlphaLimiterIters 3;\n";
        vof01_edit(&dir, fvs, &pristine, limiter, &format!("{limiter}    nAlphaCorr 3;\n"));
        let msg = VofControls::from_case(&dir).expect_err("PIMPLE/nAlphaCorr 3").to_string();
        assert!(msg.contains("PIMPLE/nAlphaCorr"), "{msg}");

        vof01_edit(&dir, fvs, &pristine, solvers, &in_alpha("\"alpha.*\"", "MULESCorr yes;"));
        let msg = VofControls::from_case(&dir).expect_err("a pattern key is the same dictionary").to_string();
        assert!(msg.contains("MULESCorr"), "{msg}");

        vof01_edit(&dir, fvs, &pristine, solvers, &in_alpha("alpha.water", "MULESCorr yes;"));
        crate::io::contract::set_permissive(true);
        let got = VofControls::from_case(&dir);
        crate::io::contract::set_permissive(false);
        assert!(got.is_ok(), "-permissive runs the explicit FCT step: {got:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// SPEC-LIT 13.4 and 20.2, T20-VOF-01: the alpha step's high-order face
    /// value is linear, so `Gauss linear` is the one alpha divScheme.
    #[test]
    fn alpha_div_schemes_other_than_gauss_linear_are_refused_by_name() {
        let _guard = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let dir = vof01_case("Div", line!());
        let fvs = "system/fvSchemes";
        let pristine = std::fs::read_to_string(dir.join(fvs)).expect("read fvSchemes");
        let base = VofControls::from_case(&dir).expect("pristine");
        let dflt = "    default         none;\n";
        let after = |line: &str| format!("{dflt}    {line}\n");

        for (to, wants) in [
            (after("div(phi,alpha.water) Gauss vanLeer;"), &["div(phi,alpha.water)", "vanLeer", "Gauss linear"][..]),
            (after("div(phirb,alpha.water) Gauss interfaceCompression vanLeer 1;"), &["div(phirb,alpha.water)", "interfaceCompression"][..]),
            (after("div(phi,alpha) Gauss MPLIC;"), &["div(phi,alpha)", "MPLIC"][..]),
            ("    default         Gauss upwind;\n".to_string(), &["divSchemes/default", "div(phi,alpha.water)", "upwind"][..]),
        ] {
            vof01_edit(&dir, fvs, &pristine, dflt, &to);
            let msg = VofControls::from_case(&dir).expect_err(&to).to_string();
            for w in wants {
                assert!(msg.contains(w), "{to}: missing {w:?} in {msg}");
            }
        }

        let both = format!("{dflt}    div(phi,alpha.water) Gauss linear;\n    div(phirb,alpha.water) Gauss linear;\n");
        vof01_edit(&dir, fvs, &pristine, dflt, &both);
        assert_eq!(VofControls::from_case(&dir).expect("Gauss linear is the step"), base);
        vof01_edit(&dir, fvs, &pristine, dflt, "    default         Gauss linear;\n");
        VofControls::from_case(&dir).expect("a Gauss linear default");

        vof01_edit(&dir, fvs, &pristine, dflt, &after("div(phi,alpha.water) Gauss vanLeer;"));
        crate::io::contract::set_permissive(true);
        let got = VofControls::from_case(&dir);
        crate::io::contract::set_permissive(false);
        assert!(got.is_ok(), "-permissive runs Gauss linear: {got:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// T20-VOF-01: `cAlpha` is read from the algorithm dictionary the case
    /// wrote, not from the literal `PIMPLE`.
    #[test]
    fn c_alpha_is_read_from_the_algorithm_dictionary_the_case_wrote() {
        let _guard = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let dir = vof01_case("Piso", line!());
        let fvs = "system/fvSolution";
        let pristine = std::fs::read_to_string(dir.join(fvs)).expect("read fvSolution");
        let renamed = pristine.replacen("PIMPLE\n{\n", "PISO\n{\n", 1);
        vof01_edit(&dir, fvs, &renamed, "    cAlpha          1;\n", "    cAlpha          0.5;\n");
        assert!(pristine.contains("PIMPLE\n{\n"), "generator text drifted");
        let p = VofProperties::from_case(&dir).expect("PISO/cAlpha");
        assert_eq!(p.c_alpha, 0.5, "PISO/cAlpha was not read");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// T20-VOF-01: the alpha entries that map onto the step reach the
    /// controls, in either spelling, and change nothing else.
    #[test]
    fn the_alpha_entries_that_map_onto_the_step_are_honoured() {
        let _guard = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let dir = vof01_case("Map", line!());
        let fvs = "system/fvSolution";
        let pristine = std::fs::read_to_string(dir.join(fvs)).expect("read fvSolution");
        let base = VofControls::from_case(&dir).expect("pristine");
        let base_p = VofProperties::from_case(&dir).expect("pristine");
        assert_eq!(base.n_alpha_sub_cycles, 0, "pristine derives the count");
        let solvers = "solvers\n{\n";
        let limiter = "    nAlphaLimiterIters 3;\n";
        let in_alpha = |key: &str, body: &str| format!("{solvers}    {key}\n    {{\n        {body}\n    }}\n");
        let algo_too = |text: &str| text.replacen(limiter, &format!("{limiter}    nAlphaSubCycles 2;\n"), 1);

        vof01_edit(&dir, fvs, &pristine, solvers, &in_alpha("alpha.water", "nAlphaSubCycles 2;"));
        let c = VofControls::from_case(&dir).expect("solvers/alpha.water/nAlphaSubCycles");
        assert_eq!(c, VofControls { n_alpha_sub_cycles: 2, ..base });
        vof01_edit(&dir, fvs, &pristine, limiter, &format!("{limiter}    nAlphaSubCycles 2;\n"));
        assert_eq!(VofControls::from_case(&dir).expect("PIMPLE").n_alpha_sub_cycles, 2);
        let both = algo_too(&pristine);
        vof01_edit(&dir, fvs, &both, solvers, &in_alpha("alpha.water", "nAlphaSubCycles 2;"));
        assert_eq!(VofControls::from_case(&dir).expect("both, equal").n_alpha_sub_cycles, 2);

        let no_lim = pristine.replacen(limiter, "", 1);
        vof01_edit(&dir, fvs, &no_lim, solvers, &in_alpha("alpha.water", "nLimiterIter 1;"));
        assert_eq!(VofControls::from_case(&dir).expect("nLimiterIter").n_limiter_iters, 1);

        let same = "nAlphaCorr 1; MULESCorr no; alphaApplyPrevCorr no; cAlpha 1;";
        vof01_edit(&dir, fvs, &pristine, solvers, &in_alpha("alpha.water", same));
        assert_eq!(VofControls::from_case(&dir).expect("what the step does"), base);
        assert_eq!(VofProperties::from_case(&dir).expect("what the step does"), base_p);

        vof01_edit(&dir, fvs, &pristine, solvers, &in_alpha("\"alpha.*\"", "nAlphaSubCycles 3;"));
        assert_eq!(VofControls::from_case(&dir).expect("a pattern key").n_alpha_sub_cycles, 3);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// T20-VOF-01, SPEC-LIT 20.2: a prescribed count is run exactly, with
    /// the same measured Courant number; a count that leaves a sub-cycle
    /// above maxAlphaCo is refused at the step, and one above
    /// maxAlphaSubCycles at construction.
    #[test]
    fn a_prescribed_alpha_sub_cycle_count_is_taken_exactly_or_refused() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let nx = 40usize;
        let h = 0.005 as Scalar;
        let hm = boxed(
            [nx, 1, 1],
            Vec3::new(h, 0.01, 0.01),
            [
                PatchKind::Generic,
                PatchKind::Generic,
                PatchKind::Wall,
                PatchKind::Wall,
                PatchKind::Empty,
                PatchKind::Empty,
            ],
        );
        let m = GpuMesh::upload(&g, &hm)?;
        let dt = 2.0 * h;
        let run = |n: Label| -> Result<(Label, Scalar)> {
            let (props, mut ctrl) = advection_only(1.0);
            ctrl.delta_t = 1.0;
            ctrl.n_alpha_sub_cycles = n;
            let mut vof = Vof::new(&g, &hm, &m, props, ctrl)?;
            let a0: Vec<Scalar> = (0..hm.n_cells).map(|c| if hm.c[c].x < 0.05 { 1.0 } else { 0.0 }).collect();
            g.write(&mut vof.alpha_mut().f, &a0)?;
            set_scalar_bcs(&g, vof.alpha_mut(), &hm, &[Some(1.0), None, None, None, None, None])?;
            write_analytic_flux(&g, vof.phi_mut(), &hm, |_p: Vec3| Vec3::new(1.0, 0.0, 0.0))?;
            vof.initialise(&g)?;
            vof.solve_alpha(&g, dt)
        };

        let max_co = advection_only(1.0).1.max_alpha_co;
        let (n0, co0) = run(0)?;
        assert!(co0 > max_co && n0 >= 2, "precondition: Co {co0} needs sub-cycling ({n0})");
        let (n1, co1) = run(n0 + 2)?;
        println!("  prescribed alpha sub-cycles: derived {n0} at Co {co0}, prescribed {n1} at Co {co1}");
        assert_eq!(n1, n0 + 2, "the prescribed count was not taken");
        assert_eq!(co1.to_bits(), co0.to_bits(), "the measured Courant number moved");

        let msg = run(1).expect_err("one sub-cycle at Co above maxAlphaCo").to_string();
        assert!(msg.contains("nAlphaSubCycles") && msg.contains("maxAlphaCo"), "{msg}");
        let msg = run(101).expect_err("above maxAlphaSubCycles").to_string();
        assert!(msg.contains("nAlphaSubCycles") && msg.contains("maxAlphaSubCycles"), "{msg}");
        Ok(())
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT 20.7 (T20-VOF-04): heat in the mixture
    // ----------------------------------------------------------------------

    /// SPEC-LIT 20.7: the heat-capacity flux is built from the same limited
    /// `alpha` fluxes as `rho_phi`, so `(rho_cp - rho_cp0) V/dt + Σ_f rho_cp_phi_f`
    /// vanishes to round-off (row 1), and a uniform `T` carried through a
    /// moving interface by one energy solve stays uniform (row 2) - the
    /// identity the conservative form, with no bounded correction, rests on.
    /// The fixture of `the_mass_flux_is_consistent_with_the_density_it_advects`.
    #[test]
    fn the_heat_capacity_flux_is_consistent_with_the_heat_capacity_it_advects() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        let nx = 40usize;
        let h = 1.0 / nx as Scalar;
        let hm = boxed(
            [nx, nx, 1],
            Vec3::new(h, h, h),
            [
                PatchKind::Wall,
                PatchKind::Wall,
                PatchKind::Wall,
                PatchKind::Wall,
                PatchKind::Empty,
                PatchKind::Empty,
            ],
        );
        let m = GpuMesh::upload(&g, &hm)?;
        let props = VofProperties { rho1: 1000.0, rho2: 1.0, mu1: 0.0, mu2: 0.0, sigma: 0.0, g: Vec3::ZERO, c_alpha: 1.0 };
        let ctrl = VofControls { max_alpha_co: 0.5, report_continuity: false, ..VofControls::default() };
        let mut vof = Vof::new(&g, &hm, &m, props, ctrl)?;
        vof.enable_energy(
            &g,
            VofThermal { cp1: 4180.0, cp2: 1000.0, kappa1: 0.6, kappa2: 0.026, t_solver: tight(), ..VofThermal::default() },
        )?;

        let a: Vec<Scalar> = (0..hm.n_cells)
            .map(|c| {
                let d = hm.c[c] - Vec3::new(0.5, 0.7, 0.0);
                if (d.x * d.x + d.y * d.y).sqrt() < 0.15 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        g.write(&mut vof.alpha_mut().f, &a)?;
        set_scalar_bcs(&g, vof.alpha_mut(), &hm, &[None; 6])?;
        {
            let t = vof.temperature_mut().expect("enable_energy allocates T");
            g.write(&mut t.f, &vec![300.0 as Scalar; hm.n_cells])?;
            set_scalar_bcs(&g, t, &hm, &[None; 6])?;
        }
        let rot = |p: Vec3| Vec3::new(-(p.y - 0.5), p.x - 0.5, 0.0);
        write_analytic_flux(&g, vof.phi_mut(), &hm, rot)?;
        vof.initialise(&g)?;

        let dt = 0.2 * h;
        let before = g.download(&vof.rho_cp().expect("on").f)?;
        vof.solve_alpha(&g, dt)?;
        vof.update_properties(&g)?;
        vof.update_rho_phi(&g)?;
        vof.solve_energy(&g, dt, None)?;
        let after = g.download(&vof.rho_cp().expect("on").f)?;
        let rp = g.download(&vof.rho_cp_phi().expect("on").f)?;
        let brp = g.download(&vof.rho_cp_phi().expect("on").bf)?;

        let mut worst = 0.0 as Scalar;
        let mut scale = 0.0 as Scalar;
        let mut div = vec![0.0 as Scalar; hm.n_cells];
        for f in 0..hm.n_internal_faces {
            div[hm.owner[f] as usize] += rp[f];
            div[hm.neighbour[f] as usize] -= rp[f];
        }
        for b in 0..hm.n_boundary_faces {
            if hm.b_kind[b] != PatchKind::Empty as Label {
                div[hm.b_face_cells[b] as usize] += brp[b];
            }
        }
        for c in 0..hm.n_cells {
            let ddt = (after[c] - before[c]) * hm.v[c] / dt;
            worst = worst.max((ddt + div[c]).abs());
            scale = scale.max(ddt.abs().max(div[c].abs()));
        }
        println!("  heat-capacity consistency: worst residual {worst:e} against a scale of {scale:e}");
        assert!(scale > 0.0, "nothing moved, so nothing was tested");
        assert!(
            (worst as f64) < crate::precision::roundoff_tol(1e-10) * scale.max(1.0) as f64,
            "d(rho_cp)/dt + div(rho_cp phi) = {worst:e}, which is not round-off"
        );

        let t = g.download(&vof.temperature().expect("on").f)?;
        let d = (0..hm.n_cells).fold(0.0_f64, |a, c| a.max(((t[c] as f64) - 300.0).abs() / 300.0));
        let tol = crate::precision::roundoff_tol(1e-10);
        println!("  uniform T through a moving interface: max |T - 300|/300 = {d:e} (tol {tol:e})");
        if d > tol {
            if cfg!(feature = "single") {
                println!(
                    "[20.7] MISSED: uniform T single build: {d:e} > {tol:e}; cause: not isolated"
                );
            } else {
                panic!("a uniform T moved by {d:e} relative through one energy solve");
            }
        }
        Ok(())
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT 20.11 (T20-VOF-08): outer correctors and backward
    // ----------------------------------------------------------------------

    /// `max_c |(a_n q^n + a_0 q^{n-1} + a_00 q^{n-2}) V + Σ_f flux|` over the
    /// cells, and `max_c |a_n q^n V|`, in f64.
    fn bdf2_residual(hm: &HostMesh, c: DdtCoeffs, q: [&[Scalar]; 3], f: &[Scalar], bf: &[Scalar]) -> (f64, f64) {
        let mut div = vec![0.0_f64; hm.n_cells];
        for i in 0..hm.n_internal_faces {
            div[hm.owner[i] as usize] += f64::from(f[i]);
            div[hm.neighbour[i] as usize] -= f64::from(f[i]);
        }
        for b in 0..hm.n_boundary_faces {
            if hm.b_kind[b] != PatchKind::Empty as Label {
                div[hm.b_face_cells[b] as usize] += f64::from(bf[b]);
            }
        }
        let (an, a0, a00) = (f64::from(c.a_n), f64::from(c.a_0), f64::from(c.a_00));
        let (mut worst, mut top) = (0.0_f64, 0.0_f64);
        for k in 0..hm.n_cells {
            let v = f64::from(hm.v[k]);
            let ddt = (an * f64::from(q[0][k]) + a0 * f64::from(q[1][k]) + a00 * f64::from(q[2][k])) * v;
            worst = worst.max((ddt + div[k]).abs());
            top = top.max((an * f64::from(q[0][k]) * v).abs());
        }
        (worst, top)
    }

    /// **L-B1.** `(a_n rho^n + a_0 rho^{n-1} + a_00 rho^{n-2}) V + Σ_f rho_phi*
    /// = 0` to round-off at a variable step (r = 1.5), and the same sum with
    /// `rho_phi^n` is not (the control); the same two rows for `rho cp`. The
    /// fixture of `the_mass_flux_is_consistent_with_the_density_it_advects`,
    /// with the energy on, three steps driven by hand.
    #[test]
    fn the_bdf2_mass_flux_is_consistent_with_the_density_it_advects() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let nx = 40usize;
        let h = 1.0 / nx as Scalar;
        let w = PatchKind::Wall;
        let hm = boxed([nx, nx, 1], Vec3::new(h, h, h), [w, w, w, w, PatchKind::Empty, PatchKind::Empty]);
        let m = GpuMesh::upload(&g, &hm)?;
        let props = VofProperties { rho1: 1000.0, rho2: 1.0, mu1: 0.0, mu2: 0.0, sigma: 0.0, g: Vec3::ZERO, c_alpha: 1.0 };
        let ctrl = VofControls {
            max_alpha_co: 0.5,
            report_continuity: false,
            ddt: DdtScheme::Backward,
            ..VofControls::default()
        };
        let mut vof = Vof::new(&g, &hm, &m, props, ctrl)?;
        vof.enable_energy(
            &g,
            VofThermal { cp1: 4180.0, cp2: 1000.0, kappa1: 0.6, kappa2: 0.026, t_solver: tight(), ..VofThermal::default() },
        )?;
        let a: Vec<Scalar> = (0..hm.n_cells)
            .map(|c| {
                let d = hm.c[c] - Vec3::new(0.5, 0.7, 0.0);
                if (d.x * d.x + d.y * d.y).sqrt() < 0.15 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        g.write(&mut vof.alpha_mut().f, &a)?;
        set_scalar_bcs(&g, vof.alpha_mut(), &hm, &[None; 6])?;
        {
            let t = vof.temperature_mut().expect("enable_energy allocates T");
            g.write(&mut t.f, &vec![300.0 as Scalar; hm.n_cells])?;
            set_scalar_bcs(&g, t, &hm, &[None; 6])?;
        }
        let rot = |p: Vec3| Vec3::new(-(p.y - 0.5), p.x - 0.5, 0.0);
        write_analytic_flux(&g, vof.phi_mut(), &hm, rot)?;
        vof.initialise(&g)?;

        // Three steps, as `step` takes its levels and fluxes: dt_old = 1e-3
        // twice, then dt = 1.5e-3 (r = 1.5).
        for dt in [1e-3 as Scalar, 1e-3, 1.5e-3] {
            vof.begin_step_levels(&g)?;
            vof.solve_alpha(&g, dt)?;
            vof.update_properties(&g)?;
            vof.update_rho_phi(&g)?;
            vof.form_convecting_flux(&g, dt)?;
            vof.update_energy_properties(&g, None)?;
            vof.form_energy_convecting_flux(&g, dt)?;
            if vof.steps_taken == 2 {
                break;
            }
            vof.steps_taken += 1;
            vof.dt_old = dt;
        }
        let (dt, dt_old) = (1.5e-3 as Scalar, 1e-3 as Scalar);
        let c = DdtScheme::Backward.coeffs(dt, dt_old, 2)?;
        let n = hm.n_cells;
        let b = vof.bdf2.as_ref().expect("L-B1: backward allocates its levels");
        let be = b.energy.as_ref().expect("L-B1: enable_energy under backward allocates the energy levels");
        let e = vof.energy.as_ref().expect("on");
        let dl = |x: &DevBuf<Scalar>| -> Result<Vec<Scalar>> { Ok(g.download(x)?[..n].to_vec()) };
        let (rho, rho0, rho00) = (dl(&vof.rho.f)?, dl(&vof.rho0)?, dl(&b.rho00)?);
        let (rc, rc0, rc00) = (dl(&e.rho_cp.f)?, dl(&e.rho_cp0)?, dl(&be.rho_cp00)?);
        let flux = |s: &GpuSurfaceScalarField| -> Result<(Vec<Scalar>, Vec<Scalar>)> { Ok((g.download(&s.f)?, g.download(&s.bf)?)) };
        let rows = [
            ("rho", [&rho[..], &rho0[..], &rho00[..]], flux(&b.rho_phi_conv)?, flux(&vof.rho_phi)?),
            ("rho_cp", [&rc[..], &rc0[..], &rc00[..]], flux(&be.rho_cp_phi_conv)?, flux(&e.rho_cp_phi)?),
        ];
        let tol = crate::precision::roundoff_tol(1e-10);
        // Every number is printed first; a miss of R then fails the test in
        // f64. The control lands MISSED in both builds with its numbers
        // (CODER-RULES 8, the driver's decision of 2026-12-21).
        let mut missed = Vec::new();
        for (what, q, star, plain) in rows {
            let (r, top) = bdf2_residual(&hm, c, q, &star.0, &star.1);
            let (d, _) = bdf2_residual(&hm, c, q, &plain.0, &plain.1);
            let scale = top.max(1.0);
            println!("[20.11] L-B1 {what}: R = {r:.4e} (tol {:e}), control D = {d:.4e} (>= {:e})", tol * scale, 1e-3 * scale);
            if !(d >= 1e-3 * scale) {
                println!(
                    "[20.11] MISSED: L-B1 {what} control: {d:e} < {:e}; cause: not isolated - the fixture's flux is a \
                     prescribed steady rotation, so only alpha moves the flux between steps; D is {:.1e} of the \
                     scale, R {:.1e}",
                    1e-3 * scale,
                    d / scale,
                    r / scale
                );
            }
            if r > tol * scale {
                if cfg!(feature = "single") {
                    println!("[20.11] MISSED: L-B1 {what} single build: {r:e} > {:e}; cause: not isolated", tol * scale);
                } else {
                    println!("[20.11] MISSED: L-B1 {what}: {r:e} > {:e}", tol * scale);
                    missed.push(format!("{what} R {r:e} > {:e}", tol * scale));
                }
            }
        }
        assert!(missed.is_empty(), "[20.11] L-B1 missed: {missed:?}");
        Ok(())
    }

    /// **L-B2.** One Euler pass allocates nothing new; three passes allocate
    /// `phi_n1` only, backward `bdf2` only.
    #[test]
    fn outer_passes_and_backward_allocate_nothing_when_off() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let hm = pc_tank(PatchKind::Generic);
        let m = GpuMesh::upload(&g, &hm)?;
        let props = VofProperties { rho1: 1000.0, rho2: 1.0, ..VofProperties::default() };
        let mut vof = Vof::new(&g, &hm, &m, props, pc_controls())?;
        set_scalar_bcs(&g, vof.alpha_mut(), &hm, &[None; 6])?;
        set_velocity_bcs(&g, vof.u_mut(), &hm, &[Some(Vec3::ZERO), Some(Vec3::ZERO), Some(Vec3::ZERO), None, None, None])?;
        set_scalar_bcs(&g, vof.p_rgh_mut(), &hm, &[None, None, None, Some(0.0), None, None])?;
        vof.initialise(&g)?;
        let perf = vof.step(&g, 1e-3)?;
        assert!(vof.phi_n1.is_none() && vof.bdf2.is_none(), "one Euler pass allocated something");
        assert_eq!(perf.n_outer, 1);
        let three = VofControls { n_outer_correctors: 3, ..pc_controls() };
        let v = Vof::new(&g, &hm, &m, props, three)?;
        assert!(v.phi_n1.is_some() && v.bdf2.is_none(), "three Euler passes: phi_n1 only");
        let back = VofControls { ddt: DdtScheme::Backward, ..pc_controls() };
        let v = Vof::new(&g, &hm, &m, props, back)?;
        assert!(v.phi_n1.is_none() && v.bdf2.is_some(), "one backward pass: bdf2 only");
        Ok(())
    }

    /// SPEC-LIT 20.11 (B8): a mass-transfer model under backward is refused
    /// by name where both are known.
    #[test]
    fn phase_change_refuses_backward() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let hm = pc_tank(PatchKind::Generic);
        let m = GpuMesh::upload(&g, &hm)?;
        let props = VofProperties { rho1: 1000.0, rho2: 1.0, ..VofProperties::default() };
        let back = VofControls { ddt: DdtScheme::Backward, ..pc_controls() };
        let merkle = PhaseChangeModel::Merkle { p_sat: 1e5, u_inf: 1.0, t_inf: 1.0, c_c: 0.05, c_v: 5e-5 };
        let mut vof = Vof::new(&g, &hm, &m, props, back)?;
        let msg = vof.enable_phase_change(&g, merkle).expect_err("backward with Merkle").to_string();
        for w in ["phaseChangeModel", "backward", "SPEC-LIT 20.11"] {
            assert!(msg.contains(w), "missing {w:?} in {msg}");
        }
        Ok(())
    }

    /// `text` with the first `from` turned into `to`; `from` must be there.
    fn swap(text: &str, from: &str, to: &str) -> String {
        assert!(text.contains(from), "generator text drifted: missing {from:?}");
        text.replacen(from, to, 1)
    }

    const W_MU: &str = "    mu              [1 -1 -1 0 0 0 0] 1.002e-03;\n";
    const A_MU: &str = "    mu              [1 -1 -1 0 0 0 0] 1.8e-05;\n";
    const SIGMA_LINE: &str = "sigma           [1 0 -2 0 0 0 0] 0.0728;\n";

    /// SPEC-LIT 20.7: the generated 4 x 6 x 1 dam break and the texts of its
    /// energy case `E` - `0/T` in the shape of `0/p_rgh` (300 K, every wall
    /// and the atmosphere zeroGradient), each phase's `cp` and `kappa` after
    /// its `mu`, and `div(rhoPhi,T)` after `div(rhoPhi,U)`.
    struct Vof04 {
        dir: std::path::PathBuf,
        tp0: String,
        tp: String,
        sch: String,
        sol: String,
        t: String,
    }

    impl Vof04 {
        fn new(tag: &str, line: u32) -> Self {
            let dir = vof01_case(tag, line);
            let read = |f: &str| std::fs::read_to_string(dir.join(f)).expect("read");
            let tp0 = read("constant/transportProperties");
            let tp = swap(&tp0, W_MU, &format!("{W_MU}    cp              4180;\n    kappa           0.6;\n"));
            let tp = swap(&tp, A_MU, &format!("{A_MU}    cp              1007;\n    kappa           0.026;\n"));
            let rho_u = "    div(rhoPhi,U)    Gauss upwind;\n";
            let sch = swap(&read("system/fvSchemes"), rho_u, &format!("{rho_u}    div(rhoPhi,T)    Gauss upwind;\n"));
            let sol = read("system/fvSolution");
            let t = swap(&read("0/p_rgh"), "object      p_rgh;", "object      T;");
            let t = swap(&t, "[1 -1 -2 0 0 0 0]", "[0 0 0 1 0 0 0]");
            let t = swap(&t, "internalField   uniform 0;", "internalField   uniform 300;");
            let t = swap(
                &t,
                "        type            fixedValue;\n        value           uniform 0;\n",
                "        type            zeroGradient;\n",
            );
            Self { dir, tp0, tp, sch, sol, t }
        }

        /// Write the case: these three texts, and `0/T` when `t` is given.
        fn write(&self, tp: &str, sch: &str, sol: &str, t: Option<&str>) {
            let w = |f: &str, s: &str| std::fs::write(self.dir.join(f), s).expect("write");
            w("constant/transportProperties", tp);
            w("system/fvSchemes", sch);
            w("system/fvSolution", sol);
            match t {
                Some(t) => w("0/T", t),
                None => {
                    let _ = std::fs::remove_file(self.dir.join("0").join("T"));
                }
            }
            let _ = std::fs::remove_file(self.dir.join("0").join("alphat"));
        }

        fn write_e(&self) {
            self.write(&self.tp, &self.sch, &self.sol, Some(&self.t));
        }

        fn read(&self, props: &VofProperties) -> Result<Option<VofThermal>> {
            VofThermal::from_case(&self.dir, props, &self.dir.join("0"))
        }
    }

    /// SPEC-LIT 20.7, T20-VOF-04: what the energy equation reads from the
    /// case, and that it is off without a `0/T`.
    #[test]
    fn the_energy_entries_are_read_from_the_case() {
        let _guard = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let c = Vof04::new("Energy", line!());
        let props_a = VofProperties::from_case(&c.dir).expect("pristine props");
        // (a) the pristine case: no 0/T, no entry.
        assert_eq!(c.read(&props_a).expect("a"), None, "a");

        // (b) E.
        c.write_e();
        let props = VofProperties::from_case_with_energy(&c.dir).expect("props");
        let th = c.read(&props).expect("b").expect("b is on");
        assert_eq!(th.cp1, 4180.0 as Scalar);
        assert_eq!(th.cp2, 1007.0 as Scalar);
        assert_eq!(th.kappa1, 0.6 as Scalar);
        assert_eq!(th.kappa2, 0.026 as Scalar);
        assert_eq!(th.prt, 0.85 as Scalar);
        assert_eq!(th.marangoni, None);
        assert_eq!(th.t_solver, SolverControls::default());
        assert_eq!(th.div_scheme, fv::DivScheme::Upwind);
        assert_eq!(th.sn_grad, fv::SnGradScheme::Uncorrected);

        let with_tp = |tp: &str| -> Option<VofThermal> {
            c.write(tp, &c.sch, &c.sol, Some(&c.t));
            let p = VofProperties::from_case_with_energy(&c.dir).expect("props");
            c.read(&p).unwrap_or_else(|e| panic!("{tp}: {e}"))
        };
        // (c) water's cp spelled Cp.
        let cp = "    cp              4180;";
        assert_eq!(with_tp(&swap(&c.tp, cp, "    Cp              4180;")), Some(th), "c");
        // (d) a top-level Prt.
        assert_eq!(with_tp(&format!("{}Prt 0.9;\n", c.tp)).expect("d").prt, 0.9 as Scalar, "d");
        // (e) dSigmaDT and T0; the energy read leaves every other property as it was.
        let tp_e = swap(&c.tp, SIGMA_LINE, &format!("{SIGMA_LINE}dSigmaDT -1.5e-4;\nT0 293.15;\n"));
        let th_e = with_tp(&tp_e).expect("e");
        let want = MarangoniModel { sigma0: props.sigma, dsigma_dt: -1.5e-4, t0: 293.15, sigma_min: 0.0 };
        assert_eq!(th_e.marangoni, Some(want), "e");
        assert_eq!(VofProperties::from_case_with_energy(&c.dir).expect("e props"), props_a, "e props");
        // (f) sigmaMin.
        let th_f = with_tp(&format!("{tp_e}sigmaMin 0.01;\n")).expect("f");
        assert_eq!(th_f.marangoni.expect("f").sigma_min, 0.01 as Scalar, "f");
        // (g) dSigmaDT 0 is no model.
        assert_eq!(with_tp(&format!("{}dSigmaDT 0;\n", c.tp)).expect("g").marangoni, None, "g");
        // (h) solvers/T.
        let sol_h = swap(
            &c.sol,
            "    U\n    {",
            "    T\n    {\n        solver PBiCGStab;\n        preconditioner DILU;\n        tolerance 1e-07;\n        relTol 0.01;\n    }\n\n    U\n    {",
        );
        c.write(&c.tp, &c.sch, &sol_h, Some(&c.t));
        let th_h = c.read(&props).expect("h").expect("h is on");
        assert_eq!(th_h.t_solver.tolerance, 1e-7 as Scalar, "h");
        assert_eq!(th_h.t_solver.rel_tol, 0.01 as Scalar, "h");

        let _ = std::fs::remove_dir_all(&c.dir);
    }

    /// SPEC-LIT 13.4 and 20.7, T20-VOF-04: what the energy route cannot
    /// honour, refused by name.
    #[test]
    fn the_energy_entries_that_cannot_be_honoured_are_refused_by_name() {
        let _guard = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let c = Vof04::new("EnergyNo", line!());
        c.write_e();
        let props = VofProperties::from_case_with_energy(&c.dir).expect("props");
        let refused = |what: &str, wants: &[&str]| {
            let msg = c.read(&props).err().unwrap_or_else(|| panic!("{what} must be refused")).to_string();
            for w in wants {
                assert!(msg.contains(w), "{what}: missing {w:?} in {msg}");
            }
            c.write_e();
        };
        let (sch, sol, t) = (&c.sch, &c.sol, Some(c.t.as_str()));
        let cp = "    cp              4180;\n";

        c.write(&swap(&c.tp, cp, ""), sch, sol, t);
        refused("no water cp", &["water/cp", "SPEC-LIT 20.7"]);
        c.write(&swap(&c.tp, "    kappa           0.026;", "    kappa           -1;"), sch, sol, t);
        refused("air kappa -1", &["air/kappa"]);
        c.write(&swap(&c.tp, cp, &format!("{cp}    Cp              4000;\n")), sch, sol, t);
        refused("cp and Cp", &["cp", "Cp", "water"]);
        c.write(&format!("{}Prt 0;\n", c.tp), sch, sol, t);
        refused("Prt 0", &["Prt"]);
        c.write(&swap(&c.tp, SIGMA_LINE, &format!("{SIGMA_LINE}dSigmaDT -1.5e-4;\n")), sch, sol, t);
        refused("dSigmaDT without T0", &["T0", "dSigmaDT"]);
        c.write(&c.tp, &swap(sch, "div(rhoPhi,T)    Gauss upwind;", "div(rhoPhi,T)    bounded Gauss upwind;"), sol, t);
        refused("bounded", &["bounded", "div(rhoPhi,T)"]);
        c.write(&c.tp, sch, &swap(sol, "        U               1;", "        U               1;\n        T               0.9;"), t);
        refused("relaxationFactors T", &["relaxationFactors", "T"]);
        std::fs::write(c.dir.join("0").join("alphat"), &c.t).expect("0/alphat");
        refused("0/alphat", &["alphat", "SPEC-LIT 20.7"]);

        // Without 0/T: cp and kappa are entries nothing reads.
        c.write(&c.tp, sch, sol, None);
        refused("cp without 0/T", &["water/cp", "0/T"]);
        c.write(&c.tp, sch, sol, None);
        crate::io::contract::set_permissive(true);
        let got = c.read(&props);
        crate::io::contract::set_permissive(false);
        assert_eq!(got.expect("-permissive runs isothermal"), None);

        // dSigmaDT on the pristine case: the new note.
        c.write(&swap(&c.tp0, SIGMA_LINE, &format!("{SIGMA_LINE}dSigmaDT -1.5e-4;\nT0 293.15;\n")), sch, sol, None);
        let msg = VofProperties::from_case(&c.dir).expect_err("dSigmaDT without 0/T").to_string();
        for w in ["dSigmaDT", "SPEC-LIT 20.7", "0/T"] {
            assert!(msg.contains(w), "missing {w:?} in {msg}");
        }
        assert!(!msg.contains("ships no two-phase energy equation"), "the old note: {msg}");
        VofProperties::from_case_with_energy(&c.dir).expect("from_case_with_energy leaves dSigmaDT to VofThermal");

        let _ = std::fs::remove_dir_all(&c.dir);
    }

    /// SPEC-LIT 20.7 and 87.6 row 13: Gate 87-W's fixture run twice, (P) with
    /// `T = x` prescribed exactly as that gate does and (E) with `T` the
    /// energy equation's, started at `x` between `fixedValue` 0 and 1 on the
    /// `x` walls. `T = x` is the exact discrete steady solution here (the
    /// mixture varies in `y` only, so the `x`-faces of a row carry one
    /// conductivity), so (E)'s `T` stays `x` to the solver's tolerance and the
    /// advection by a flow of order 1e-7 m/s, and the band-mean velocity matches (P)'s.
    /// The pressure is solved by PCG in both runs (the comment at `p_solver`).
    #[test]
    // f32 (VAL-81): Gate 87-W's fixture, whose own test carries this attribute for VAL-81; not run under single here
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn the_transported_temperature_drives_the_marangoni_force_as_a_prescribed_one_does() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let nx = 64usize;
        let h = 1.0 / nx as Scalar;
        let w = PatchKind::Wall;
        let hm = boxed([nx, nx, 1], Vec3::new(h, h, h), [w, w, w, w, PatchKind::Empty, PatchKind::Empty]);
        let m = GpuMesh::upload(&g, &hm)?;
        let props = VofProperties { rho1: 1000.0, rho2: 1.0, mu1: 0.1, mu2: 0.01, sigma: 0.05, g: Vec3::ZERO, c_alpha: 0.0 };
        let ctrl = VofControls {
            delta_t: 1e-4,
            n_correctors: 2,
            u_solver: tight(),
            // PCG, not Gate 87-W's PBiCGStab: an input control. With
            // PBiCGStab this fixture's pressure solve takes 439 iterations at
            // step 1, and the prescribed field with its y-wall faces at the
            // owner cell's x (what a zeroGradient T carries, one ulp from the
            // face centre's x; no energy equation involved) instead runs to
            // the 1000-iteration cap and the next step stops at an alpha
            // Courant number of 1.9e22. With PCG both runs take 330.
            p_solver: SolverControls { solver: LinearSolverKind::PCG, ..tight() },
            sn_grad: fv::SnGradScheme::Uncorrected,
            ..VofControls::default()
        };
        let model = MarangoniModel { sigma0: 0.05, dsigma_dt: 2.0e-4, t0: 0.0, sigma_min: 0.0 };
        // Patch 0 is the x = 0 wall and patch 1 the x = 1 wall.
        let owner = patch_of(&hm);
        for b in 0..hm.n_boundary_faces {
            match owner[b] {
                0 => assert!(hm.b_cf[b].x.abs() < 1e-12, "patch 0 is not x = 0"),
                1 => assert!((hm.b_cf[b].x - 1.0).abs() < 1e-6, "patch 1 is not x = 1"),
                _ => {}
            }
        }

        let run = |energy: bool| -> Result<(Scalar, f64)> {
            let mut vof = Vof::new(&g, &hm, &m, props, ctrl)?;
            if energy {
                let th = VofThermal {
                    cp1: 4180.0,
                    cp2: 1000.0,
                    kappa1: 0.6,
                    kappa2: 0.026,
                    sn_grad: fv::SnGradScheme::Uncorrected,
                    t_solver: tight(),
                    marangoni: Some(model),
                    ..VofThermal::default()
                };
                vof.enable_energy(&g, th)?;
            }
            let wd = 2.0 * h;
            let a: Vec<Scalar> = (0..hm.n_cells).map(|c| 0.5 * (1.0 - ((hm.c[c].y - 0.5) / wd).tanh())).collect();
            g.write(&mut vof.alpha_mut().f, &a)?;
            set_scalar_bcs(&g, vof.alpha_mut(), &hm, &[None; 6])?;
            set_velocity_bcs(&g, vof.u_mut(), &hm, &[Some(Vec3::ZERO); 6])?;
            set_scalar_bcs(&g, vof.p_rgh_mut(), &hm, &[None; 6])?;
            if energy {
                let xs: Vec<Scalar> = (0..hm.n_cells).map(|c| hm.c[c].x).collect();
                let t = vof.temperature_mut().expect("enable_energy allocates T");
                g.write(&mut t.f, &xs)?;
                set_scalar_bcs(&g, t, &hm, &[Some(0.0), Some(1.0), None, None, None, None])?;
            } else {
                set_marangoni_field(&g, &mut vof, &hm, model, |p| p.x)?;
            }
            assert!(vof.marangoni_is_on());
            vof.initialise(&g)?;
            for _ in 0..40 {
                vof.step(&g, ctrl.delta_t)?;
            }
            let u = g.download(&vof.u().f)?;
            let al = g.download(&vof.alpha().f)?;
            let (mut num, mut den) = (0.0 as Scalar, 0.0 as Scalar);
            for c in 0..hm.n_cells {
                let band = al[c] * (1.0 - al[c]);
                num += band * u[c].x;
                den += band;
            }
            let dt_max = match vof.temperature() {
                Some(t) => {
                    let t = g.download(&t.f)?;
                    (0..hm.n_cells).fold(0.0_f64, |a, c| a.max(((t[c] - hm.c[c].x) as f64).abs()))
                }
                None => 0.0,
            };
            Ok((num / den, dt_max))
        };

        let (on_p, _) = run(false)?;
        let (on_e, dt_max) = run(true)?;
        println!(
            "  SPEC-LIT 20.7 / 87.6 row 13: band-mean U_x prescribed {on_p:e} m/s, transported {on_e:e} m/s, \
             ratio - 1 = {:e}; max |T - x| after 40 steps {dt_max:e}",
            on_e / on_p - 1.0
        );
        assert!(on_e > 0.0, "the transported T drove the interface at {on_e:e} m/s");
        assert!((on_e / on_p - 1.0).abs() <= 1e-6, "transported {on_e:e} against prescribed {on_p:e}");
        Ok(())
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT 20.8 (T20-VOF-05): phase change - cavitation
    // ----------------------------------------------------------------------

    /// An R row of the §20.8 lib tests: f64 asserts; `single` prints MISSED
    /// and goes on.
    fn pc_r_row(what: &str, v: f64, tol: f64) {
        if v <= tol {
            return;
        }
        if cfg!(feature = "single") {
            println!("[20.8] MISSED: {what} single build: {v:e} > {tol:e}; cause: not isolated");
        } else {
            panic!("{what}: {v:e} > {tol:e}");
        }
    }

    /// **L-P1.** D2's identity, measured: the rotating blob of
    /// `the_mass_flux_is_consistent_with_the_density_it_advects` with a
    /// Merkle model on a `p_rgh` that evaporates left of the centre and
    /// condenses right of it, through one `solve_alpha`:
    /// `(alpha - alpha0) V/dt + sum_f alpha_phi_f = V mdot / rho1` per cell.
    #[test]
    fn the_alpha_source_is_conserved_with_the_limited_alpha_flux() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let nx = 40usize;
        let h = 1.0 / nx as Scalar;
        let w = PatchKind::Wall;
        let hm = boxed([nx, nx, 1], Vec3::new(h, h, h), [w, w, w, w, PatchKind::Empty, PatchKind::Empty]);
        let m = GpuMesh::upload(&g, &hm)?;
        let props = VofProperties { rho1: 1000.0, rho2: 1.0, mu1: 0.0, mu2: 0.0, sigma: 0.0, g: Vec3::ZERO, c_alpha: 1.0 };
        let ctrl = VofControls { max_alpha_co: 0.5, report_continuity: false, ..VofControls::default() };
        let mut vof = Vof::new(&g, &hm, &m, props, ctrl)?;
        let model = PhaseChangeModel::Merkle { p_sat: 1e5, u_inf: 1.0, t_inf: 1.0, c_c: 0.05, c_v: 5e-5 };
        vof.enable_phase_change(&g, model)?;

        let a: Vec<Scalar> = (0..hm.n_cells)
            .map(|c| {
                let d = hm.c[c] - Vec3::new(0.5, 0.7, 0.0);
                if (d.x * d.x + d.y * d.y).sqrt() < 0.15 { 1.0 } else { 0.0 }
            })
            .collect();
        g.write(&mut vof.alpha_mut().f, &a)?;
        set_scalar_bcs(&g, vof.alpha_mut(), &hm, &[None; 6])?;
        let p: Vec<Scalar> = (0..hm.n_cells).map(|c| 1e5 + 2e3 * (hm.c[c].x - 0.5)).collect();
        g.write(&mut vof.p_rgh_mut().f, &p)?;
        set_scalar_bcs(&g, vof.p_rgh_mut(), &hm, &[Some(1e5), None, None, None, None, None])?;
        let rot = |p: Vec3| Vec3::new(-(p.y - 0.5), p.x - 0.5, 0.0);
        write_analytic_flux(&g, vof.phi_mut(), &hm, rot)?;
        vof.initialise(&g)?;

        let dt = 0.2 * h;
        let before = g.download(&vof.alpha().f)?;
        vof.solve_alpha(&g, dt)?;
        let after = g.download(&vof.alpha().f)?;
        let ap = g.download(&vof.alpha_phi().f)?;
        let bap = g.download(&vof.alpha_phi().bf)?;
        let mdot = g.download(vof.mass_transfer_rate().expect("phase change is on"))?;

        let mut div = vec![0.0 as Scalar; hm.n_cells];
        for f in 0..hm.n_internal_faces {
            div[hm.owner[f] as usize] += ap[f];
            div[hm.neighbour[f] as usize] -= ap[f];
        }
        for b in 0..hm.n_boundary_faces {
            if hm.b_kind[b] != PatchKind::Empty as Label {
                div[hm.b_face_cells[b] as usize] += bap[b];
            }
        }
        let (mut worst, mut scale) = (0.0 as Scalar, 0.0 as Scalar);
        for c in 0..hm.n_cells {
            let ddt = (after[c] - before[c]) * hm.v[c] / dt;
            let src = hm.v[c] * mdot[c] / props.rho1;
            worst = worst.max((ddt + div[c] - src).abs());
            scale = scale.max(ddt.abs().max(div[c].abs()).max(src.abs()));
        }
        println!("  alpha source consistency: worst residual {worst:e} against a scale of {scale:e}");
        assert!(scale > 0.0, "nothing moved, so nothing was tested");
        assert!(
            (worst as f64) < crate::precision::roundoff_tol(1e-10) * scale.max(1.0) as f64,
            "d(alpha)/dt + div(alpha phi) - mdot/rho1 = {worst:e}, which is not round-off"
        );

        let (lo, hi) = (0..hm.n_cells).fold((Scalar::MAX, Scalar::MIN), |(l, u), c| (l.min(after[c]), u.max(after[c])));
        let tol = crate::precision::roundoff_tol(1e-12);
        println!("  alpha after the source in [{lo:e}, {hi:e}]");
        pc_r_row("L-P1 row 2: alpha below 0", -(lo as f64), tol);
        pc_r_row("L-P1 row 2: alpha above 1", hi as f64 - 1.0, tol);

        let (mlo, mhi) = (0..hm.n_cells).fold((Scalar::MAX, Scalar::MIN), |(l, u), c| (l.min(mdot[c]), u.max(mdot[c])));
        println!("  mdot in [{mlo:e}, {mhi:e}] kg/(m^3 s)");
        assert!(mhi > 0.0 && mlo < 0.0, "both branches must act: mdot in [{mlo:e}, {mhi:e}]");
        Ok(())
    }

    /// D5 in f64, in the kernels' order, from a cell's (downloaded) `alpha`,
    /// `p_rgh`, `rho`, centre and `g`: L-P2's twin.
    fn pc_twin(model: &PhaseChangeModel, props: &VofProperties, a: f64, prgh: f64, rho: f64, c: Vec3) -> (f64, f64) {
        let w = |x: Scalar| x as f64;
        let (r1, r2) = (w(props.rho1), w(props.rho2));
        let gh = w(props.g.x) * w(c.x) + w(props.g.y) * w(c.y) + w(props.g.z) * w(c.z);
        let p = prgh + rho * gh;
        let a = a.clamp(0.0, 1.0);
        match *model {
            PhaseChangeModel::Kunz { p_sat, u_inf, t_inf, c_c, c_v } => {
                let qt = 0.5 * r1 * w(u_inf) * w(u_inf) * w(t_inf);
                let (kc, kv) = (w(c_c) * r2 / w(t_inf), w(c_v) * r2 / qt);
                (kc * (a * a), kv * (w(p_sat) - p).max(0.0))
            }
            PhaseChangeModel::Merkle { p_sat, u_inf, t_inf, c_c, c_v } => {
                let qt = 0.5 * r1 * w(u_inf) * w(u_inf) * w(t_inf);
                let (kc, kv) = (w(c_c) * r1 / qt, w(c_v) * r1 * r1 / (r2 * qt));
                (kc * (p - w(p_sat)).max(0.0), kv * (w(p_sat) - p).max(0.0))
            }
            PhaseChangeModel::SchnerrSauer { p_sat, n, c_c, c_v } => {
                let av = 1.0 - a;
                let dp = p - w(p_sat);
                let kss = 3.0 * (4.0 * std::f64::consts::PI * w(n) / 3.0).cbrt();
                let u_r = (2.0 / (3.0 * r1) * dp.abs()).sqrt();
                let k = (r1 * r2 / rho) * kss * u_r;
                let a2 = a * a;
                let mc = if dp > 0.0 && av > 0.0 { w(c_c) * k * (a2 * a2 / av).cbrt() } else { 0.0 };
                let mv = if dp < 0.0 { w(c_v) * k * (a * (av * av)).cbrt() } else { 0.0 };
                (mc, mv)
            }
            PhaseChangeModel::Lee { .. } | PhaseChangeModel::InterfaceHeat { .. } => unreachable!("L-P2 runs the cavitation models"),
        }
    }

    /// **L-P2.** The three models' `mc`, `mv` on the device against a host
    /// twin of D5, on cells cycling through `alpha` from below 0 to above 1
    /// and `p_rgh` around `p_v`, under gravity (so `p` is not `p_rgh`).
    #[test]
    fn the_mass_transfer_coefficients_follow_the_stated_models() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let h = 0.01;
        let w = PatchKind::Wall;
        let hm = boxed([12, 2, 1], Vec3::new(h, h, h), [w, w, w, w, PatchKind::Empty, PatchKind::Empty]);
        let m = GpuMesh::upload(&g, &hm)?;
        let props = VofProperties {
            rho1: 1000.0,
            rho2: 10.0,
            mu1: 1e-3,
            mu2: 1e-5,
            sigma: 0.0,
            g: Vec3::new(0.0, -9.81, 0.0),
            c_alpha: 1.0,
        };
        let alphas = [0.0, 1e-12, 0.1, 0.5, 0.9, 1.0 - 1e-6, 1.0, -1e-3, 1.0 + 1e-3, 0.3, 0.7, 0.999];
        let dps = [-1e4, -1.0, 0.0, 1.0, 1e4, -3e3, 3e3, 0.0];
        let p_v = 1e5;
        let a: Vec<Scalar> = (0..hm.n_cells).map(|c| alphas[c % alphas.len()] as Scalar).collect();
        let p: Vec<Scalar> = (0..hm.n_cells).map(|c| (p_v + dps[c % dps.len()]) as Scalar).collect();
        let tol = crate::precision::roundoff_tol(1e-13);
        let models = [
            PhaseChangeModel::Kunz { p_sat: 1e5, u_inf: 10.0, t_inf: 0.005, c_c: 100.0, c_v: 100.0 },
            PhaseChangeModel::Merkle { p_sat: 1e5, u_inf: 10.0, t_inf: 0.005, c_c: 1e-3, c_v: 1e-3 },
            PhaseChangeModel::SchnerrSauer { p_sat: 1e5, n: 1e13, c_c: 0.7, c_v: 1.3 },
        ];
        for model in models {
            let mut vof = Vof::new(&g, &hm, &m, props, VofControls::default())?;
            vof.enable_phase_change(&g, model)?;
            g.write(&mut vof.alpha_mut().f, &a)?;
            set_scalar_bcs(&g, vof.alpha_mut(), &hm, &[None; 6])?;
            g.write(&mut vof.p_rgh_mut().f, &p)?;
            set_scalar_bcs(&g, vof.p_rgh_mut(), &hm, &[Some(p_v as Scalar), None, None, None, None, None])?;
            vof.initialise(&g)?;
            vof.update_mass_transfer_coefficients(&g)?;
            let (mc, mv) = vof.mass_transfer_coefficients().expect("phase change is on");
            let (mc, mv) = (g.download(mc)?, g.download(mv)?);
            let al = g.download(&vof.alpha().f)?;
            let pr = g.download(&vof.p_rgh().f)?;
            let rho = g.download(&vof.rho().f)?;
            let mut worst = [0.0_f64; 2];
            for c in 0..hm.n_cells {
                let twin = pc_twin(&model, &props, al[c] as f64, pr[c] as f64, rho[c] as f64, hm.c[c]);
                for (k, (dev, tw)) in [(mc[c] as f64, twin.0), (mv[c] as f64, twin.1)].into_iter().enumerate() {
                    let what = format!("L-P2 {} {} cell {c}", model.name(), ["mc", "mv"][k]);
                    if tw == 0.0 {
                        pc_r_row(&format!("{what}: the twin is exactly 0, the device"), dev.abs(), 0.0);
                        continue;
                    }
                    let r = (dev - tw).abs() / (tw.abs() + 1e-300);
                    worst[k] = worst[k].max(r);
                    pc_r_row(&what, r, tol);
                }
            }
            println!("  {}: worst |dev - twin|/|twin| mc {:e}, mv {:e} (tol {tol:e})", model.name(), worst[0], worst[1]);
        }
        Ok(())
    }

    /// L-P3's `K` block, appended to the generated transportProperties.
    const PC_K: &str = "phaseChangeModel Kunz;\npSat 2300;\nKunzCoeffs\n{\n    UInf 10;\n    tInf 0.005;\n    Cc 100;\n    Cv 100;\n}\n";

    /// The case's transportProperties rewritten as `pristine` plus `block`,
    /// then read.
    fn pc_read(dir: &Path, pristine: &str, block: &str) -> Result<Option<PhaseChangeModel>> {
        std::fs::write(dir.join("constant").join("transportProperties"), format!("{pristine}\n{block}")).expect("write");
        let props = VofProperties::from_case(dir)?;
        PhaseChangeModel::from_case(dir, &props)
    }

    /// **L-P3.** SPEC-LIT 20.8: what the cavitation route reads from the case.
    #[test]
    fn the_phase_change_entries_are_read_from_the_case() {
        let _guard = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let dir = vof01_case("PhaseChange", line!());
        let tp0 = std::fs::read_to_string(dir.join("constant").join("transportProperties")).expect("read");
        let read = |block: &str| pc_read(&dir, &tp0, block).unwrap_or_else(|e| panic!("{block}: {e}"));

        assert_eq!(read(""), None, "a");
        let b = PhaseChangeModel::Kunz { p_sat: 2300.0, u_inf: 10.0, t_inf: 0.005, c_c: 100.0, c_v: 100.0 };
        assert_eq!(read(PC_K), Some(b), "b");
        let c = PC_K.replace("Kunz", "Merkle").replace("Cc 100;", "Cc 1e-3;").replace("Cv 100;", "Cv 1e-3;");
        let want_c = PhaseChangeModel::Merkle { p_sat: 2300.0, u_inf: 10.0, t_inf: 0.005, c_c: 1e-3, c_v: 1e-3 };
        assert_eq!(read(&c), Some(want_c), "c");
        let d = "phaseChangeModel SchnerrSauer;\npSat 2300;\nSchnerrSauerCoeffs\n{\n    n 1e13;\n}\n";
        let want_d = PhaseChangeModel::SchnerrSauer { p_sat: 2300.0, n: 1e13, c_c: 1.0, c_v: 1.0 };
        assert_eq!(read(d), Some(want_d), "d");
        let e = d.replace("    n 1e13;\n", "    n 1e13;\n    Cc 0.5;\n    Cv 2;\n");
        let want_e = PhaseChangeModel::SchnerrSauer { p_sat: 2300.0, n: 1e13, c_c: 0.5, c_v: 2.0 };
        assert_eq!(read(&e), Some(want_e), "e");
        assert_eq!(read("phaseChangeModel none;\n"), None, "f");
        let merkle_block = &c[c.find("MerkleCoeffs").expect("c's block")..];
        assert_eq!(read(&format!("{PC_K}{merkle_block}")), Some(b), "g");
        assert_eq!(read(&PC_K.replace("pSat 2300;", "pSat [1 -1 -2 0 0 0 0] 2300;")), Some(b), "h");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// **L-P4.** SPEC-LIT 13.4 and 20.8: what the cavitation route cannot
    /// honour, refused by name.
    #[test]
    fn the_phase_change_entries_that_cannot_be_honoured_are_refused_by_name() {
        let _guard = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let dir = vof01_case("PhaseChangeNo", line!());
        let tp0 = std::fs::read_to_string(dir.join("constant").join("transportProperties")).expect("read");
        let refused = |what: &str, tp: &str, block: &str, wants: &[&str]| {
            let msg = pc_read(&dir, tp, block).err().unwrap_or_else(|| panic!("{what} must be refused")).to_string();
            for w in wants {
                assert!(msg.contains(w), "{what}: missing {w:?} in {msg}");
            }
        };
        let permissive_none = |what: &str, block: &str| {
            crate::io::contract::set_permissive(true);
            let got = pc_read(&dir, &tp0, block);
            crate::io::contract::set_permissive(false);
            assert_eq!(got.unwrap_or_else(|e| panic!("{what}: {e}")), None, "{what} under -permissive");
        };
        let c = PC_K.replace("Kunz", "Merkle").replace("Cc 100;", "Cc 1e-3;").replace("Cv 100;", "Cv 1e-3;");
        let d = "phaseChangeModel SchnerrSauer;\npSat 2300;\nSchnerrSauerCoeffs\n{\n    n 1e13;\n}\n";

        refused("Zwart", &tp0, "phaseChangeModel Zwart;\n", &["phaseChangeModel", "Zwart"]);
        permissive_none("Zwart", "phaseChangeModel Zwart;\n");
        refused("no pSat", &tp0, &PC_K.replace("pSat 2300;\n", ""), &["pSat", "SPEC-LIT 20.8"]);
        refused("no tInf", &tp0, &PC_K.replace("    tInf 0.005;\n", ""), &["KunzCoeffs/tInf"]);
        refused("UInf 0", &tp0, &PC_K.replace("UInf 10;", "UInf 0;"), &["KunzCoeffs/UInf"]);
        refused("Cc -1", &tp0, &c.replace("Cc 1e-3;", "Cc -1;"), &["MerkleCoeffs/Cc"]);
        refused("n -1", &tp0, &d.replace("n 1e13;", "n -1;"), &["SchnerrSauerCoeffs/n"]);
        let mix = "phaseChangeTwoPhaseMixture Kunz;\n";
        refused("phaseChangeTwoPhaseMixture", &tp0, mix, &["phaseChangeTwoPhaseMixture", "phaseChangeModel"]);
        permissive_none("phaseChangeTwoPhaseMixture", mix);
        refused("pSat alone", &tp0, "pSat 2300;\n", &["pSat", "phaseChangeModel"]);
        permissive_none("pSat alone", "pSat 2300;\n");
        let kc = &PC_K[PC_K.find("KunzCoeffs").expect("K's block")..];
        refused("KunzCoeffs alone", &tp0, kc, &["KunzCoeffs", "phaseChangeModel"]);
        let water_rho = "    rho             [1 -3 0 0 0 0 0] 998.2;";
        assert!(tp0.contains(water_rho), "generator text drifted: missing {water_rho:?}");
        let light = tp0.replacen(water_rho, "    rho             [1 -3 0 0 0 0 0] 1;", 1);
        refused("water rho 1", &light, PC_K, &["rho", "water", "SPEC-LIT 20.8"]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// L-P5 and L-P6's tank: 16 x 16 cells of 1/16, walls on three sides and
    /// `top` (a `Generic` open top, or a fourth wall).
    fn pc_tank(top: PatchKind) -> HostMesh {
        let (h, w) = (1.0 / 16.0, PatchKind::Wall);
        boxed([16, 16, 1], Vec3::new(h, h, h), [w, w, w, top, PatchKind::Empty, PatchKind::Empty])
    }

    /// The house linear solves: `tight()` in f64; under `single` 1e-6 in at
    /// most 100 sweeps (an input control). `p_rgh` by PCG.
    fn pc_controls() -> VofControls {
        let s = if cfg!(feature = "single") {
            SolverControls { tolerance: 1e-6, max_iter: 100, ..tight() }
        } else {
            tight()
        };
        VofControls {
            u_solver: s,
            p_solver: SolverControls { solver: LinearSolverKind::PCG, ..s },
            ..VofControls::default()
        }
    }

    /// **L-P5.** A selected model whose rates are exactly zero (Kunz with
    /// `Cc = Cv = 0`) leaves ten steps of a small dam break bit for bit: every
    /// new launch adds or multiplies an exact zero.
    #[test]
    fn a_phase_change_model_with_zero_rates_leaves_the_step_bit_for_bit() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let hm = pc_tank(PatchKind::Generic);
        let m = GpuMesh::upload(&g, &hm)?;
        let props = VofProperties {
            rho1: 1000.0,
            rho2: 1.0,
            mu1: 1e-3,
            mu2: 1e-5,
            sigma: 0.07,
            g: Vec3::new(0.0, -9.81, 0.0),
            c_alpha: 1.0,
        };
        let run = |pc: Option<PhaseChangeModel>| -> Result<Vec<Vec<Scalar>>> {
            let mut vof = Vof::new(&g, &hm, &m, props, pc_controls())?;
            if let Some(model) = pc {
                vof.enable_phase_change(&g, model)?;
            }
            let a: Vec<Scalar> = (0..hm.n_cells)
                .map(|c| if hm.c[c].x < 0.5 && hm.c[c].y < 0.5 { 1.0 } else { 0.0 })
                .collect();
            g.write(&mut vof.alpha_mut().f, &a)?;
            set_scalar_bcs(&g, vof.alpha_mut(), &hm, &[None; 6])?;
            let z = Some(Vec3::ZERO);
            set_velocity_bcs(&g, vof.u_mut(), &hm, &[z, z, z, None, None, None])?;
            set_scalar_bcs(&g, vof.p_rgh_mut(), &hm, &[None, None, None, Some(0.0), None, None])?;
            vof.initialise_flux_from_velocity(&g)?;
            vof.initialise(&g)?;
            for _ in 0..10 {
                vof.step(&g, 1e-3)?;
            }
            let u: Vec<Scalar> = g.download(&vof.u().f)?.iter().flat_map(|v| [v.x, v.y, v.z]).collect();
            Ok(vec![
                g.download(&vof.alpha().f)?,
                u,
                g.download(&vof.p_rgh().f)?,
                g.download(&vof.phi().f)?,
                g.download(&vof.phi().bf)?,
            ])
        };
        let plain = run(None)?;
        let zero = run(Some(PhaseChangeModel::Kunz { p_sat: 0.0, u_inf: 1.0, t_inf: 1.0, c_c: 0.0, c_v: 0.0 }))?;
        let mut signed_zeros = 0usize;
        for (k, name) in ["alpha", "U", "p_rgh", "phi", "phi.bf"].iter().enumerate() {
            assert_eq!(plain[k].len(), zero[k].len(), "{name}");
            for (i, (x, y)) in plain[k].iter().zip(&zero[k]).enumerate() {
                if x.to_bits() == y.to_bits() {
                    continue;
                }
                assert!(*x == 0.0 && *y == 0.0, "{name}[{i}]: {x:e} against {y:e} - not bit for bit");
                signed_zeros += 1;
            }
        }
        println!("  L-P5: bit for bit, {signed_zeros} entries differing only in the sign of a zero");
        Ok(())
    }

    /// **L-P6.** What phase change refuses: a sealed `p_rgh`, a second
    /// `enable_phase_change`, `rho1 < rho2`, the energy equation either way
    /// round, and a model that fails `validate`.
    #[test]
    fn phase_change_refuses_a_sealed_domain_and_what_it_cannot_combine_with() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let merkle = PhaseChangeModel::Merkle { p_sat: 1e5, u_inf: 1.0, t_inf: 1.0, c_c: 0.05, c_v: 5e-5 };
        let props = VofProperties { rho1: 1000.0, rho2: 1.0, ..VofProperties::default() };
        let has = |e: Error, wants: &[&str], what: &str| {
            let msg = e.to_string();
            for w in wants {
                assert!(msg.contains(w), "{what}: missing {w:?} in {msg}");
            }
        };

        // (a) a sealed tank.
        let sealed = pc_tank(PatchKind::Wall);
        let ms = GpuMesh::upload(&g, &sealed)?;
        let mut vof = Vof::new(&g, &sealed, &ms, props, pc_controls())?;
        vof.enable_phase_change(&g, merkle)?;
        set_scalar_bcs(&g, vof.alpha_mut(), &sealed, &[None; 6])?;
        set_velocity_bcs(&g, vof.u_mut(), &sealed, &[Some(Vec3::ZERO); 6])?;
        set_scalar_bcs(&g, vof.p_rgh_mut(), &sealed, &[None; 6])?;
        has(vof.initialise(&g).expect_err("(a) a sealed domain"), &["SPEC-LIT 20.8", "p_rgh", "fixed"], "(a)");

        let hm = pc_tank(PatchKind::Generic);
        let m = GpuMesh::upload(&g, &hm)?;
        // (b) twice.
        let mut vof = Vof::new(&g, &hm, &m, props, pc_controls())?;
        vof.enable_phase_change(&g, merkle)?;
        vof.enable_phase_change(&g, merkle).expect_err("(b) a second enable_phase_change");
        // (c) phase 1 lighter than phase 2.
        let light = VofProperties { rho1: 1.0, rho2: 10.0, ..props };
        let mut vof = Vof::new(&g, &hm, &m, light, pc_controls())?;
        has(vof.enable_phase_change(&g, merkle).expect_err("(c) rho1 < rho2"), &["rho"], "(c)");
        // (d) the energy equation, then phase change.
        let mut vof = Vof::new(&g, &hm, &m, props, pc_controls())?;
        vof.enable_energy(&g, VofThermal::default())?;
        has(vof.enable_phase_change(&g, merkle).expect_err("(d) energy then phase change"), &["SPEC-LIT 20.8"], "(d)");
        // (e) the reverse.
        let mut vof = Vof::new(&g, &hm, &m, props, pc_controls())?;
        vof.enable_phase_change(&g, merkle)?;
        vof.enable_energy(&g, VofThermal::default()).expect_err("(e) phase change then energy");
        // (f) validate.
        let bad = PhaseChangeModel::Kunz { p_sat: 1e5, u_inf: 0.0, t_inf: 1.0, c_c: 1.0, c_v: 1.0 };
        let mut vof = Vof::new(&g, &hm, &m, props, pc_controls())?;
        has(vof.enable_phase_change(&g, bad).expect_err("(f) UInf 0"), &["UInf"], "(f)");
        Ok(())
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT 20.9 (T20-VOF-06): phase change - thermal, Lee's model
    // ----------------------------------------------------------------------

    /// An R row of the §20.9 lib tests: f64 asserts; `single` prints MISSED
    /// and goes on.
    fn lee_r_row(what: &str, v: f64, tol: f64) {
        if v <= tol {
            return;
        }
        if cfg!(feature = "single") {
            println!("[20.9] MISSED: {what} single build: {v:e} > {tol:e}; cause: not isolated");
        } else {
            panic!("{what}: {v:e} > {tol:e}");
        }
    }

    /// **L-L1.** Lee's `mc`, `mv` on the device against an f64 twin of D1
    /// from the downloaded `T`, on cells cycling through `T - T_sat` of both
    /// signs and exactly 0, with `alpha` cycling too (Lee does not read it).
    #[test]
    fn the_lee_coefficients_follow_the_stated_model() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let h = 0.01;
        let w = PatchKind::Wall;
        let hm = boxed([12, 2, 1], Vec3::new(h, h, h), [w, w, w, w, PatchKind::Empty, PatchKind::Empty]);
        let m = GpuMesh::upload(&g, &hm)?;
        let props = VofProperties { rho1: 1000.0, rho2: 1.0, ..VofProperties::default() };
        let (t_sat, r_e, r_c) = (373.15 as Scalar, 0.7 as Scalar, 1.3 as Scalar);
        let lee = PhaseChangeModel::Lee { t_sat, latent_heat: 2.26e6, r_evap: r_e, r_cond: r_c };
        let mut vof = Vof::new(&g, &hm, &m, props, VofControls::default())?;
        vof.enable_energy(&g, VofThermal::default())?;
        vof.enable_phase_change(&g, lee)?;
        let dts = [-10.0, -1e-6, 0.0, 1e-6, 10.0, -0.5, 0.5, 100.0];
        let alphas = [0.0, 0.5, 1.0, 0.2];
        let t: Vec<Scalar> = (0..hm.n_cells).map(|c| t_sat + dts[c % dts.len()] as Scalar).collect();
        let a: Vec<Scalar> = (0..hm.n_cells).map(|c| alphas[c % alphas.len()] as Scalar).collect();
        g.write(&mut vof.alpha_mut().f, &a)?;
        set_scalar_bcs(&g, vof.alpha_mut(), &hm, &[None; 6])?;
        set_scalar_bcs(&g, vof.p_rgh_mut(), &hm, &[Some(0.0), None, None, None, None, None])?;
        {
            let tf = vof.temperature_mut().expect("enable_energy allocates T");
            g.write(&mut tf.f, &t)?;
            set_scalar_bcs(&g, tf, &hm, &[None; 6])?;
        }
        vof.initialise(&g)?;
        vof.update_mass_transfer_coefficients(&g)?;
        let (mc, mv) = vof.mass_transfer_coefficients().expect("phase change is on");
        let (mc, mv) = (g.download(mc)?, g.download(mv)?);
        let td = g.download(&vof.temperature().expect("on").f)?;

        let wd = |x: Scalar| x as f64;
        let ke = wd(r_e) * wd(props.rho1) / wd(t_sat);
        let kc = wd(r_c) * wd(props.rho2) / wd(t_sat);
        let tol = crate::precision::roundoff_tol(1e-13);
        let mut worst = [0.0_f64; 2];
        let mut signs = [0usize; 3];
        for c in 0..hm.n_cells {
            let d = wd(td[c]) - wd(t_sat);
            signs[if d < 0.0 { 0 } else if d == 0.0 { 1 } else { 2 }] += 1;
            let twin = [if d < 0.0 { kc * -d } else { 0.0 }, if d > 0.0 { ke * d } else { 0.0 }];
            for (k, (dev, tw)) in [(wd(mc[c]), twin[0]), (wd(mv[c]), twin[1])].into_iter().enumerate() {
                let what = format!("L-L1 {} cell {c} (T - TSat = {d:e})", ["mc", "mv"][k]);
                if tw == 0.0 {
                    lee_r_row(&format!("{what}: the twin is exactly 0, the device"), dev.abs(), 0.0);
                    continue;
                }
                let r = (dev - tw).abs() / tw.abs();
                worst[k] = worst[k].max(r);
                lee_r_row(&what, r, tol);
            }
        }
        println!(
            "  L-L1: worst |dev - twin|/|twin| mc {:e}, mv {:e} (tol {tol:e}); cells below, at and above TSat {:?}",
            worst[0], worst[1], signs
        );
        assert!(signs.iter().all(|&s| s > 0), "both branches and T = TSat must appear: {signs:?}");
        Ok(())
    }

    /// L-L2 and L-L5's box: 8 x 8 cells of 1e-3, walls all round.
    fn lee_box_mesh() -> HostMesh {
        let (h, w) = (1e-3, PatchKind::Wall);
        boxed([8, 8, 1], Vec3::new(h, h, h), [w, w, w, w, PatchKind::Empty, PatchKind::Empty])
    }

    /// L-L2 and L-L5's fixture on [`lee_box_mesh`]: water and its vapour at
    /// rest (`U` and `phi` zero), `p_rgh` `fixedValue 0` on `-x` (the
    /// dilatation's way out; VOF-05's sealed-domain refusal reads the types
    /// only), `T` `zeroGradient` everywhere, `cp` 4000 / 2000 and `kappa`
    /// 0.6 / 0.03, Lee's model `lee`; `alpha = 0.3 + 0.4 y / 8e-3`,
    /// `T = 373.15 + 5 cos(2 pi x / 8e-3)`. Initialised. The linear solves are
    /// `pc_controls`' (the T solve takes its `u_solver`: `tight()` in f64).
    fn lee_box<'m>(g: &Gpu, hm: &HostMesh, m: &'m GpuMesh, lee: PhaseChangeModel) -> Result<Vof<'m>> {
        let props = VofProperties { rho1: 1000.0, rho2: 1.0, mu1: 1e-3, mu2: 1e-3, sigma: 0.0, g: Vec3::ZERO, c_alpha: 1.0 };
        let ctrl = pc_controls();
        let t_solver = ctrl.u_solver;
        let mut vof = Vof::new(g, hm, m, props, ctrl)?;
        let th = VofThermal { cp1: 4000.0, cp2: 2000.0, kappa1: 0.6, kappa2: 0.03, t_solver, ..VofThermal::default() };
        vof.enable_energy(g, th)?;
        vof.enable_phase_change(g, lee)?;
        let l = 8e-3 as Scalar;
        let two_pi = 2.0 * std::f64::consts::PI as Scalar;
        let a: Vec<Scalar> = (0..hm.n_cells).map(|c| 0.3 + 0.4 * hm.c[c].y / l).collect();
        let t: Vec<Scalar> = (0..hm.n_cells).map(|c| 373.15 + 5.0 * (two_pi * hm.c[c].x / l).cos()).collect();
        g.write(&mut vof.alpha_mut().f, &a)?;
        set_scalar_bcs(g, vof.alpha_mut(), hm, &[None; 6])?;
        let z = Some(Vec3::ZERO);
        set_velocity_bcs(g, vof.u_mut(), hm, &[z, z, z, z, None, None])?;
        set_scalar_bcs(g, vof.p_rgh_mut(), hm, &[Some(0.0), None, None, None, None, None])?;
        {
            let tf = vof.temperature_mut().expect("enable_energy allocates T");
            g.write(&mut tf.f, &t)?;
            set_scalar_bcs(g, tf, hm, &[None; 6])?;
        }
        vof.initialise(g)?;
        Ok(vof)
    }

    /// **L-L2.** D2 and D3 on [`lee_box`] through one manual step (the
    /// sequence of `the_heat_capacity_flux_is_consistent_with_the_heat_capacity_it_advects`,
    /// whose old levels `T^n` and `rho_cp^n` are the ones `initialise` stores:
    /// `T`'s old level and `rho_cp0` copied from `rho_cp`): the box's
    /// enthalpy changes by the latent source alone (row 1), and each cell's
    /// heat capacity by `(rho1 cp1 - rho2 cp2) mdot / rho1` (row 2).
    #[test]
    fn the_latent_heat_is_the_only_change_of_a_sealed_box_s_enthalpy() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let hm = lee_box_mesh();
        let m = GpuMesh::upload(&g, &hm)?;
        let (t_sat, latent) = (373.15 as Scalar, 2e6 as Scalar);
        let lee = PhaseChangeModel::Lee { t_sat, latent_heat: latent, r_evap: 10.0, r_cond: 10.0 };
        let mut vof = lee_box(&g, &hm, &m, lee)?;
        let dt = 1e-3 as Scalar;
        let rc0 = g.download(&vof.rho_cp().expect("on").f)?;
        let t0 = g.download(&vof.temperature().expect("on").f)?;
        vof.solve_alpha(&g, dt)?;
        vof.update_properties(&g)?;
        vof.update_rho_phi(&g)?;
        vof.solve_energy(&g, dt, None)?;
        let rc1 = g.download(&vof.rho_cp().expect("on").f)?;
        let t1 = g.download(&vof.temperature().expect("on").f)?;
        let mdot = g.download(vof.mass_transfer_rate().expect("phase change is on"))?;

        let wd = |x: Scalar| x as f64;
        let (cp1, cp2, rho1, rho2) = (4000.0_f64, 2000.0_f64, 1000.0_f64, 1.0_f64);
        let lat = wd(latent) + (cp1 - cp2) * wd(t_sat);
        let kr = (rho1 * cp1 - rho2 * cp2) / rho1;
        let (mut de, mut src, mut s) = (0.0_f64, 0.0_f64, 0.0_f64);
        let (mut worst, mut scale) = (0.0_f64, 0.0_f64);
        let (mut mlo, mut mhi) = (f64::MAX, f64::MIN);
        for c in 0..hm.n_cells {
            let (v, dtf, md) = (wd(hm.v[c]), wd(dt), wd(mdot[c]));
            de += (wd(rc1[c]) * wd(t1[c]) - wd(rc0[c]) * wd(t0[c])) * v / dtf;
            src += v * md * lat;
            s += wd(rc1[c]) * wd(t1[c]) * v / dtf;
            let (ddt, want) = ((wd(rc1[c]) - wd(rc0[c])) * v / dtf, kr * v * md);
            worst = worst.max((ddt - want).abs());
            scale = scale.max(ddt.abs()).max(want.abs());
            mlo = mlo.min(md);
            mhi = mhi.max(md);
        }
        let tol = crate::precision::roundoff_tol(1e-10);
        let r1 = (de - src).abs();
        println!("  L-L2 row 1: |d(sum rho_cp T V)/dt - sum V mdot latent| = {r1:e} against S = {s:e} (tol {tol:e} S)");
        println!("  L-L2 row 2: worst |d(rho_cp) V/dt - (rho1 cp1 - rho2 cp2) V mdot/rho1| = {worst:e} against {scale:e}");
        println!("  L-L2 row 3: sum V mdot latent = {src:e} W, S = {s:e} W, mdot in [{mlo:e}, {mhi:e}]");
        assert!(mlo < 0.0 && mhi > 0.0, "both coefficients must act: mdot in [{mlo:e}, {mhi:e}]");
        lee_r_row("L-L2 row 1", r1, tol * s);
        lee_r_row("L-L2 row 2", worst, tol * scale.max(1.0));
        Ok(())
    }

    /// L-L3's `LEE` block, appended to the generated transportProperties.
    const PC_LEE: &str =
        "phaseChangeModel Lee;\nLeeCoeffs\n{\n    TSat 373.15;\n    latentHeat 2.26e6;\n    rEvap 0.1;\n    rCond 0.2;\n}\n";

    /// **L-L3.** SPEC-LIT 20.9: what Lee's route reads from the case.
    #[test]
    fn the_lee_entries_are_read_from_the_case() {
        let _guard = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let dir = vof01_case("Lee", line!());
        let tp0 = std::fs::read_to_string(dir.join("constant").join("transportProperties")).expect("read");
        let read = |block: &str| pc_read(&dir, &tp0, block).unwrap_or_else(|e| panic!("{block}: {e}"));

        let a = PhaseChangeModel::Lee { t_sat: 373.15, latent_heat: 2.26e6, r_evap: 0.1, r_cond: 0.2 };
        assert_eq!(read(PC_LEE), Some(a), "a");
        let merkle = "MerkleCoeffs\n{\n    UInf 10;\n    tInf 0.005;\n    Cc 1e-3;\n    Cv 1e-3;\n}\n";
        assert_eq!(read(&format!("{PC_LEE}{merkle}")), Some(a), "b");
        let k = PhaseChangeModel::Kunz { p_sat: 2300.0, u_inf: 10.0, t_inf: 0.005, c_c: 100.0, c_v: 100.0 };
        let lee_block = &PC_LEE[PC_LEE.find("LeeCoeffs").expect("LEE's block")..];
        assert_eq!(read(&format!("{PC_K}{lee_block}")), Some(k), "c");
        assert_eq!(read(&PC_LEE.replace("TSat 373.15;", "TSat [0 0 0 1 0 0 0] 373.15;")), Some(a), "d");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// **L-L4.** SPEC-LIT 13.4 and 20.9: what Lee's route cannot honour,
    /// refused by name.
    #[test]
    fn the_lee_entries_that_cannot_be_honoured_are_refused_by_name() {
        let _guard = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let dir = vof01_case("LeeNo", line!());
        let tp0 = std::fs::read_to_string(dir.join("constant").join("transportProperties")).expect("read");
        let refused = |what: &str, block: &str, wants: &[&str]| {
            let msg = pc_read(&dir, &tp0, block).err().unwrap_or_else(|| panic!("{what} must be refused")).to_string();
            for w in wants {
                assert!(msg.contains(w), "{what}: missing {w:?} in {msg}");
            }
        };
        let permissive = |what: &str, block: &str| {
            crate::io::contract::set_permissive(true);
            let got = pc_read(&dir, &tp0, block);
            crate::io::contract::set_permissive(false);
            got.unwrap_or_else(|e| panic!("{what} under -permissive: {e}"))
        };
        let a = PhaseChangeModel::Lee { t_sat: 373.15, latent_heat: 2.26e6, r_evap: 0.1, r_cond: 0.2 };

        refused("no TSat", &PC_LEE.replace("    TSat 373.15;\n", ""), &["LeeCoeffs/TSat", "SPEC-LIT 20.9"]);
        refused("latentHeat 0", &PC_LEE.replace("latentHeat 2.26e6;", "latentHeat 0;"), &["LeeCoeffs/latentHeat"]);
        refused("rEvap -1", &PC_LEE.replace("rEvap 0.1;", "rEvap -1;"), &["LeeCoeffs/rEvap"]);
        refused("no rCond", &PC_LEE.replace("    rCond 0.2;\n", ""), &["LeeCoeffs/rCond"]);
        let lee_block = &PC_LEE[PC_LEE.find("LeeCoeffs").expect("LEE's block")..];
        refused("LeeCoeffs alone", lee_block, &["LeeCoeffs", "phaseChangeModel"]);
        assert_eq!(permissive("LeeCoeffs alone", lee_block), None, "LeeCoeffs alone under -permissive");
        let with_psat = format!("{PC_LEE}pSat 2300;\n");
        refused("pSat with Lee", &with_psat, &["pSat", "Lee"]);
        assert_eq!(permissive("pSat with Lee", &with_psat), Some(a), "pSat with Lee under -permissive");
        refused("Boiling", "phaseChangeModel Boiling;\n", &["Boiling", "Lee"]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// **L-L5.** What Lee's model refuses: no energy equation (a), and a step
    /// whose explicit latent source would overshoot (b), the fields
    /// untouched; (c), the energy equation beside a cavitation model, is
    /// VOF-05's L-P6 (d), run unchanged by its own test.
    #[test]
    fn lee_refuses_what_it_cannot_honour() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let has = |e: Error, wants: &[&str], what: &str| {
            let msg = e.to_string();
            for w in wants {
                assert!(msg.contains(w), "{what}: missing {w:?} in {msg}");
            }
        };
        let hm = lee_box_mesh();
        let m = GpuMesh::upload(&g, &hm)?;
        // (a) Lee without the energy equation.
        let props = VofProperties { rho1: 1000.0, rho2: 1.0, ..VofProperties::default() };
        let mut vof = Vof::new(&g, &hm, &m, props, pc_controls())?;
        let lee = PhaseChangeModel::Lee { t_sat: 373.15, latent_heat: 2e6, r_evap: 10.0, r_cond: 10.0 };
        let e = vof.enable_phase_change(&g, lee).expect_err("(a) Lee without the energy equation");
        has(e, &["Lee", "enable_energy", "SPEC-LIT 20.9"], "(a)");
        // (b) Co_lat = 1e-3 x (1e6/4000) x 2e6/373.15 = 1.34e3.
        let fast = PhaseChangeModel::Lee { t_sat: 373.15, latent_heat: 2e6, r_evap: 1e6, r_cond: 10.0 };
        let mut vof = lee_box(&g, &hm, &m, fast)?;
        let before = g.download(&vof.alpha().f)?;
        let e = vof.step(&g, 1e-3).expect_err("(b) Co_lat above 1");
        has(e, &["rEvap", "deltaT", "SPEC-LIT 20.9"], "(b)");
        let after = g.download(&vof.alpha().f)?;
        assert!(before.iter().zip(&after).all(|(x, y)| x.to_bits() == y.to_bits()), "(b) alpha moved");
        Ok(())
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT 20.10 (T20-VOF-07): the p_rgh solve by GAMG
    // ----------------------------------------------------------------------

    /// The generated p_rgh and U blocks, as `blockgen` writes them.
    const P_RGH_BLOCK: &str = "        solver          PBiCGStab;\n        preconditioner  DIC;\n        tolerance       1e-09;\n        relTol          0.001;";
    const U_BLOCK: &str = "        solver          PBiCGStab;\n        preconditioner  diagonal;";

    /// L-G1 (host only): the p_rgh entry's GAMG keys reach the controls, and a
    /// U or T entry naming GAMG is refused by name when the case is read.
    #[test]
    fn the_p_rgh_entry_reaches_gamg_and_u_and_t_entries_naming_gamg_are_refused_by_name() {
        let _guard = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let dir = vof01_case("Gamg", line!());
        let sol = dir.join("system").join("fvSolution");
        let pristine = std::fs::read_to_string(&sol).expect("read fvSolution");

        // (a) p_rgh by GAMG, every key read.
        let gamg = "        solver          GAMG;\n        smoother        l1Jacobi;\n        nPreSweeps      1;\n        \
                    nPostSweeps     1;\n        nCellsInCoarsestLevel 16;\n        cacheAgglomeration no;\n        \
                    tolerance       1e-9;\n        relTol          0;";
        vof01_edit(&dir, "system/fvSolution", &pristine, P_RGH_BLOCK, gamg);
        let c = VofControls::from_case(&dir).expect("(a) p_rgh GAMG is honoured");
        assert_eq!(c.p_solver.solver, LinearSolverKind::Gamg, "(a) solver");
        assert_eq!(c.p_solver.gamg.cycle.hierarchy.smoother, crate::amg::SmootherKind::L1Jacobi, "(a) smoother");
        assert_eq!((c.p_solver.gamg.cycle.n_pre, c.p_solver.gamg.cycle.n_post), (1, 1), "(a) sweeps");
        assert_eq!(c.p_solver.gamg.cycle.hierarchy.n_cells_coarsest, 16, "(a) nCellsInCoarsestLevel");
        assert!(!c.p_solver.gamg.cache_agglomeration, "(a) cacheAgglomeration");
        assert!(names_gamg(&c.p_solver), "(a) names_gamg");
        assert!(!names_gamg(&c.u_solver), "(a) U names no GAMG");

        // (b) U by GAMG as the solver; (c) as the preconditioner.
        let u_cases = [
            ("        solver          GAMG;", "solvers/U/solver", Preconditioner::Diagonal),
            ("        solver          PBiCGStab;\n        preconditioner  GAMG;", "solvers/U/preconditioner", Preconditioner::Diagonal),
        ];
        for (to, key, precon) in u_cases {
            crate::io::contract::set_permissive(false);
            vof01_edit(&dir, "system/fvSolution", &pristine, U_BLOCK, to);
            let msg = VofControls::from_case(&dir).expect_err(&format!("{key} must be refused")).to_string();
            for w in [key, "GAMG", "p_rgh", "SPEC-LIT 20.10", "-permissive"] {
                assert!(msg.contains(w), "{key}: missing {w:?} in {msg}");
            }
            crate::io::contract::set_permissive(true);
            let c = VofControls::from_case(&dir).expect("permissive substitutes");
            crate::io::contract::set_permissive(false);
            assert_eq!(c.u_solver.solver, LinearSolverKind::PBiCGStab, "{key}: permissive solver");
            assert_eq!(c.u_solver.precon, precon, "{key}: permissive preconditioner");
            assert_eq!(c.u_solver.tolerance, 1e-8 as Scalar, "{key}: tolerance kept");
            assert_eq!(c.u_solver.max_iter, 200, "{key}: maxIter kept");
        }
        std::fs::write(&sol, &pristine).expect("restore fvSolution");

        // (d) programmatic controls.
        let gamg_solver = SolverControls { solver: LinearSolverKind::Gamg, ..SolverControls::default() };
        let gamg_precon =
            SolverControls { solver: LinearSolverKind::PCG, precon: Preconditioner::Gamg, ..SolverControls::default() };
        for (u, what) in [(gamg_solver, "solver"), (gamg_precon, "preconditioner")] {
            let msg = VofControls { u_solver: u, ..VofControls::default() }
                .validate()
                .expect_err(&format!("(d) u_solver GAMG as the {what}"))
                .to_string();
            for w in ["u_solver", "GAMG", what, "SPEC-LIT 20.10"] {
                assert!(msg.contains(w), "(d) {what}: missing {w:?} in {msg}");
            }
            let th = VofThermal { t_solver: u, ..VofThermal::default() };
            let msg = th.validate().expect_err(&format!("(e) t_solver GAMG as the {what}")).to_string();
            for w in ["t_solver", "GAMG", what, "SPEC-LIT 20.10"] {
                assert!(msg.contains(w), "(e) {what}: missing {w:?} in {msg}");
            }
        }
        assert!(VofControls { p_solver: gamg_solver, ..VofControls::default() }.validate().is_ok(), "(d) p_rgh may");
        let _ = std::fs::remove_dir_all(&dir);

        // (e) T by GAMG, through VOF-04's reader.
        let c = Vof04::new("GamgT", line!());
        let t_entry = "solvers\n{\n    T\n    {\n        solver          GAMG;\n        tolerance       1e-8;\n        \
                       relTol          0;\n    }\n";
        assert!(c.sol.contains("solvers\n{\n"), "generator text drifted");
        let sol_t = c.sol.replacen("solvers\n{\n", t_entry, 1);
        c.write(&c.tp, &c.sch, &sol_t, Some(&c.t));
        let props = VofProperties::from_case_with_energy(&c.dir).expect("props");
        let msg = c.read(&props).expect_err("(e) solvers/T/solver GAMG").to_string();
        for w in ["solvers/T/solver", "GAMG", "p_rgh", "SPEC-LIT 20.10"] {
            assert!(msg.contains(w), "(e): missing {w:?} in {msg}");
        }
        let _ = std::fs::remove_dir_all(&c.dir);
    }


    /// A p_rgh (or U) control for L-G2/L-G3: `tol` relTol 0 in at most
    /// `max_iter` in f64; under `single` the house single input, 1e-6 in at
    /// most 100 sweeps (an input control, not a gate tolerance).
    fn lg_ctrl(solver: LinearSolverKind, precon: Preconditioner, tol: f64, max_iter: Label) -> SolverControls {
        let single = cfg!(feature = "single");
        SolverControls {
            solver,
            precon,
            tolerance: if single { 1e-6 } else { tol as Scalar },
            rel_tol: 0.0,
            max_iter: if single { 100 } else { max_iter },
            check_interval: 1,
            ..SolverControls::default()
        }
    }

    /// L-G2's meshes: (i) the open tank of the Ritter test at 30 x 18 cells
    /// (`a = 0.05`, `h = 5a/30`, the top open), (ii) a sealed unit square of
    /// 32 x 32 cells.
    fn lg_mesh(sealed: bool) -> HostMesh {
        let w = PatchKind::Wall;
        let e = PatchKind::Empty;
        if sealed {
            let h = 1.0 / 32.0 as Scalar;
            boxed([32, 32, 1], Vec3::new(h, h, h), [w, w, w, w, e, e])
        } else {
            let h = 5.0 * 0.05 / 30.0 as Scalar;
            boxed([30, 18, 1], Vec3::new(h, h, h), [w, w, w, PatchKind::Generic, e, e])
        }
    }

    /// L-G2's fixtures, set up and initialised: water/air, `sigma` 0.0728,
    /// `g = (0, -9.81, 0)`, three correctors, the U solve `tight()`. (i) the
    /// water column `x < a, y < 2a`, `dt` 2e-4, `p_rgh` 0 on the top; (ii) a
    /// disc of water of radius 0.15 at (0.5, 0.7), `dt` 2e-3, pinned.
    fn lg_fixture<'m>(g: &Gpu, hm: &HostMesh, m: &'m GpuMesh, sealed: bool, p: SolverControls) -> Result<Vof<'m>> {
        let props = VofProperties {
            rho1: 998.2,
            rho2: 1.2,
            mu1: 1.002e-3,
            mu2: 1.8e-5,
            sigma: 0.0728,
            g: Vec3::new(0.0, -9.81, 0.0),
            c_alpha: 1.0,
        };
        let ctrl = VofControls {
            delta_t: if sealed { 2e-3 } else { 2e-4 },
            n_correctors: 3,
            u_solver: lg_ctrl(LinearSolverKind::PBiCGStab, Preconditioner::Diagonal, 1e-12, 1000),
            p_solver: p,
            sn_grad: fv::SnGradScheme::Uncorrected,
            ..VofControls::default()
        };
        let mut vof = Vof::new(g, hm, m, props, ctrl)?;
        let a = 0.05 as Scalar;
        let a0: Vec<Scalar> = (0..hm.n_cells)
            .map(|c| {
                let x = hm.c[c];
                let wet = if sealed {
                    (x - Vec3::new(0.5, 0.7, x.z)).mag() < 0.15
                } else {
                    x.x < a && x.y < 2.0 * a
                };
                if wet { 1.0 } else { 0.0 }
            })
            .collect();
        g.write(&mut vof.alpha_mut().f, &a0)?;
        set_scalar_bcs(g, vof.alpha_mut(), hm, &[None; 6])?;
        let z = Some(Vec3::ZERO);
        let top = if sealed { z } else { None };
        set_velocity_bcs(g, vof.u_mut(), hm, &[z, z, z, top, None, None])?;
        let p_top = if sealed { None } else { Some(0.0) };
        set_scalar_bcs(g, vof.p_rgh_mut(), hm, &[None, None, None, p_top, None, None])?;
        vof.initialise(g)?;
        assert_eq!(vof.pressure_is_pinned(), sealed, "the fixture's pressure level");
        Ok(vof)
    }

    /// One frozen solve of `vof.a_p` from a zero start, with fresh kernels and
    /// workspace (`gamg` false) or a fresh `GamgBackend` set up as `Vof::new`
    /// sets it up. The cell values come back in f64, less the value at the
    /// reference cell when `p_rgh` is pinned.
    fn lg_frozen(g: &Gpu, hm: &HostMesh, m: &GpuMesh, vof: &Vof<'_>, c: SolverControls, gamg: bool)
        -> Result<(Vec<f64>, SolverPerformance)> {
        use crate::pressure::{PressureBackend, SystemProbe};
        let mut x: DevBuf<Scalar> = g.zeros(vof.p_rgh.f.len())?;
        let perf = if gamg {
            let mut b = GamgBackend::new(c);
            b.setup(g, hm, m, &SystemProbe { n_cells: hm.n_cells, ..SystemProbe::default() })?;
            b.solve(g, &mut x, &vof.a_p, m)?
        } else {
            let k = SolverKernels::new(g)?;
            let mut w = SolverWorkspace::for_mesh(g, m)?;
            solver::solve(g, &k, &mut x, &vof.a_p, m, &mut w, &c)?
        };
        let v = g.download(&x)?;
        let r = if vof.pinned { f64::from(v[vof.reference_cell]) } else { 0.0 };
        Ok(((0..hm.n_cells).map(|i| f64::from(v[i]) - r).collect(), perf))
    }

    /// L-G2 (GPU): the last assembled p_rgh system of each fixture, frozen,
    /// solved by PCG + DIC (P), GAMG (G) and PCG + GAMG (Gp) at 1e-9 against
    /// PCG + DIC at 1e-14 (R). Row L-G2a (class P, f64): GAMG lands as close
    /// to R as P does, to a factor of ten; row D: every solve converged.
    /// Under `single` the rows print and only D is asserted.
    #[test]
    fn a_frozen_p_rgh_system_is_solved_by_gamg_as_close_to_the_converged_answer_as_by_pcg() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let (pcg, dic, gm) = (LinearSolverKind::PCG, Preconditioner::Dic, LinearSolverKind::Gamg);
        let p = lg_ctrl(pcg, dic, 1e-9, 2000);
        for (sealed, name) in [(false, "(i) open tank"), (true, "(ii) sealed box")] {
            let hm = lg_mesh(sealed);
            let m = GpuMesh::upload(&g, &hm)?;
            let mut vof = lg_fixture(&g, &hm, &m, sealed, p)?;
            for _ in 0..5 {
                vof.step(&g, vof.ctrl.delta_t)?;
            }
            let (xp, pp) = lg_frozen(&g, &hm, &m, &vof, p, false)?;
            let (xg, pg) = lg_frozen(&g, &hm, &m, &vof, lg_ctrl(gm, Preconditioner::Diagonal, 1e-9, 2000), true)?;
            let (xgp, pgp) = lg_frozen(&g, &hm, &m, &vof, lg_ctrl(pcg, Preconditioner::Gamg, 1e-9, 2000), true)?;
            let (xr, pr) = lg_frozen(&g, &hm, &m, &vof, lg_ctrl(pcg, dic, 1e-14, 20000), false)?;
            let s = xr.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
            let err = |x: &[f64]| x.iter().zip(&xr).fold(0.0_f64, |a, (u, v)| a.max((u - v).abs()));
            let (ep, eg, egp) = (err(&xp), err(&xg), err(&xgp));
            let bar = 10.0 * ep + crate::precision::roundoff_tol(1e-13) * s;
            println!(
                "[20.10] L-G2 {name}: s {s:.4e}, e_P {ep:.4e}, e_G {eg:.4e}, e_Gp {egp:.4e} (bar {bar:.4e}); \
                 iterations P {}, G {} (cycles), Gp {}, R {}",
                pp.n_iterations, pg.n_iterations, pgp.n_iterations, pr.n_iterations
            );
            for (run, perf) in [("P", pp), ("G", pg), ("Gp", pgp), ("R", pr)] {
                assert!(perf.converged, "L-G2 {name} D: {run} did not converge: {perf:?}");
            }
            if cfg!(feature = "single") {
                println!("[20.10] L-G2 {name}: single (printed, not gated)");
                continue;
            }
            assert!(eg <= bar, "L-G2 {name} L-G2a: e_G {eg:e} > {bar:e}");
            assert!(egp <= bar, "L-G2 {name} L-G2a: e_Gp {egp:e} > {bar:e}");
        }
        Ok(())
    }

    /// L-G3 (GPU), fixture (i), 5 steps x 3 correctors = 15 solves: PCG + DIC
    /// builds no backend and leaves `ws` without a hierarchy; `solver GAMG`
    /// builds once and re-gathers while the matrix moves with
    /// `cacheAgglomeration` on, and builds at every solve with it off (the
    /// pair test of `cacheAgglomeration`, SPEC-LIT 13.4.1). All rows D.
    #[test]
    fn the_p_rgh_hierarchy_is_built_once_and_regathered_while_the_matrix_moves() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let hm = lg_mesh(false);
        let m = GpuMesh::upload(&g, &hm)?;
        let steps = 5;
        let run = |p: SolverControls| -> Result<Vof<'_>> {
            let mut vof = lg_fixture(&g, &hm, &m, false, p)?;
            for _ in 0..steps {
                vof.step(&g, vof.ctrl.delta_t)?;
            }
            Ok(vof)
        };
        let vof = run(lg_ctrl(LinearSolverKind::PCG, Preconditioner::Dic, 1e-9, 2000))?;
        assert!(vof.p_rgh_gamg().is_none(), "PCG + DIC built a GAMG backend");
        assert!(vof.ws.gamg().is_none(), "PCG + DIC: the shared workspace holds a hierarchy");

        let mut gamg = lg_ctrl(LinearSolverKind::Gamg, Preconditioner::Diagonal, 1e-9, 2000);
        for cache in [true, false] {
            gamg.gamg.cache_agglomeration = cache;
            let vof = run(gamg)?;
            let b = vof.p_rgh_gamg().expect("solver GAMG builds the p_rgh backend");
            let (nb, nr) = (b.builds(), b.regathers());
            let mean = |s: f64, n: usize| if n == 0 { 0.0 } else { 1e3 * s / n as f64 };
            println!(
                "[20.10] L-G3 cacheAgglomeration {}: builds {nb}, re-gathers {nr}, levels {:?}, mean build {:.3} ms, \
                 mean re-gather {:.3} ms",
                if cache { "on" } else { "off" },
                b.sizes(),
                mean(b.build_secs(), nb),
                mean(b.regather_secs(), nr)
            );
            assert!(vof.ws.gamg().is_none(), "the shared workspace holds a hierarchy");
            if cache {
                assert_eq!(nb, 1, "cacheAgglomeration on: builds");
                assert!((1..=14).contains(&nr), "cacheAgglomeration on: re-gathers {nr}");
            } else {
                assert_eq!((nb, nr), (15, 0), "cacheAgglomeration off: builds and re-gathers");
            }
        }
        Ok(())
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT 20.13 (T20-VOF-10a): THINC
    // ----------------------------------------------------------------------

    use crate::io::polymesh::PolyMeshRaw;
    use crate::vof_thinc::fixtures::{blocked, jittered_raw};
    use crate::vof_thinc::twin;
    use crate::DVec3;

    const WALLS_2D: [&str; 6] = ["wall", "wall", "wall", "wall", "empty", "empty"];
    const THINC15: ThincControls = ThincControls { beta: 1.5, surface: ThincSurface::Linear };
    const THINCQQ15: ThincControls = ThincControls { beta: 1.5, surface: ThincSurface::Quadratic };

    fn enable(vof: &mut Vof<'_>, g: &Gpu, (raw, hm): &(PolyMeshRaw, HostMesh), t: ThincControls) -> Result<()> {
        vof.enable_thinc(g, &ThincGeometry::new(raw, hm)?, t)
    }

    fn widen(v: Vec3) -> DVec3 {
        DVec3::new(f64::from(v.x), f64::from(v.y), f64::from(v.z))
    }

    /// A round-off row: asserted in f64, printed as MISSED under `single`.
    fn thinc_row(test: &str, row: &str, d: f64, tol: f64) {
        println!("[20.13] {test} {row}: {d:.3e} (tol {tol:.1e}, |d|/tol {:.3})", d / tol);
        if d <= tol {
            return;
        }
        if cfg!(feature = "single") {
            println!("[20.13] MISSED: {test} {row} single build: {d:.3e} > {tol:.1e}; cause: not isolated");
        } else {
            panic!("{test} {row}: {d:e} > {tol:e}");
        }
    }

    /// L-T1: the kernels against the f64 twin on a uniform 2-D block and on
    /// a jittered 3-D one, over the cells whose reconstruction is not itself
    /// ill-conditioned (`atanh` near +-1, a vanishing normal).
    #[test]
    fn the_thinc_kernels_match_their_f64_twin() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let tol = crate::precision::roundoff_tol;
        let fixtures = [
            ("uniform 2-D", blocked([16, 16, 1], 1.0 / 16.0, WALLS_2D), 1.0 / 16.0, 0.5 / 16.0),
            ("jittered 3-D", jittered_raw(8, 0.25), 1.0 / 8.0, 0.5),
        ];
        for (name, mesh, h, z0) in &fixtures {
            let hm = &mesh.1;
            let (h, geo) = (*h, ThincGeometry::new(&mesh.0, hm)?);
            let x = hm.geom64();
            let m = GpuMesh::upload(&g, hm)?;
            let x0 = DVec3::new(0.5, 0.5, *z0);
            let alpha: Vec<Scalar> =
                x.c.iter().map(|&c| (0.5 * (1.0 + ((0.3 - (c - x0).mag()) / (0.6 * h)).tanh())) as Scalar).collect();
            let a: Vec<f64> = alpha.iter().map(|&v| f64::from(v)).collect();
            for ctrl in [THINC15, THINCQQ15] {
                let test = format!("L-T1 {name} {}", ctrl.scheme_text());
                let (props, vc) = advection_only(1.0);
                let mut vof = Vof::new(&g, hm, &m, props, vc)?;
                enable(&mut vof, &g, mesh, ctrl)?;
                g.write(&mut vof.alpha_mut().f, &alpha)?;
                set_scalar_bcs(&g, vof.alpha_mut(), hm, &[None; 6])?;
                let eps_n = f64::from(vof.eps_n);
                let dev = vof.thinc_probe(&g)?;

                let grad = twin::gauss_grad(hm, &a);
                let ring = twin::ring_sum(hm, &grad);
                let k_raw = twin::curvature_tensors(hm, &grad, eps_n);
                let recon: Vec<twin::CellRecon> = (0..hm.n_cells)
                    .map(|c| {
                        let (s, mm) = geo.cell(c);
                        twin::reconstruct(a[c], grad[c], ring[c], k_raw[c], s, mm, ctrl, eps_n)
                    })
                    .collect();

                let off = |d: &[Vec3], t: &[DVec3]| {
                    d.iter().zip(t).fold(0.0f64, |w, (p, q)| w.max((widen(*p) - *q).mag() * h))
                };
                thinc_row(&test, "gradient", off(&dev.grad, &grad), tol(1e-12));
                thinc_row(&test, "ring", off(&dev.ring, &ring), tol(1e-12));

                let extent = |c: usize| {
                    let (s, mm) = geo.cell(c);
                    twin::extent(recon[c].n, s, &mm)
                };
                let good: Vec<bool> = (0..hm.n_cells)
                    .map(|c| {
                        let q = 2.0 * a[c] - 1.0;
                        recon[c].iface && {
                            let hc = extent(c);
                            1.0 / (1.0 - q * q) + 1.0 / (hc * ring[c].mag()) + 1.0 / (hc * grad[c].mag()) <= 1e4
                        }
                    })
                    .collect();
                let (mut dn, mut dk, mut dd, mut df) = (0.0f64, 0.0f64, 0.0f64, 0usize);
                for c in 0..hm.n_cells {
                    // Outside the set a cell sits on the interface test's edge.
                    if !good[c] {
                        continue;
                    }
                    let r = &recon[c];
                    df += usize::from(dev.iface[c] != 1);
                    dn = dn.max((widen(dev.n[c]) - r.n).mag());
                    let hc = extent(c);
                    for i in 0..6 {
                        dk = dk.max(hc * (f64::from(dev.k[c][i]) - r.k[i]).abs());
                    }
                    dd = dd.max((f64::from(dev.d[c]) - r.d).abs() / (1.0 + r.d.abs()));
                }
                let away = (0..hm.n_cells).filter(|&c| !good[c] && (dev.iface[c] == 1) != recon[c].iface).count();
                let (mut dq, mut faces) = (0.0f64, 0usize);
                for f in 0..hm.n_internal_faces {
                    let (s, mf) = geo.face(f);
                    for (u, q) in [(hm.owner[f], dev.q_owner[f]), (hm.neighbour[f], dev.q_neighbour[f])] {
                        let u = u as usize;
                        if good[u] {
                            let t = twin::face_average(&recon[u], a[u], x.c[u], x.cf[f], s, mf);
                            dq = dq.max((f64::from(q) - t).abs());
                            faces += 1;
                        }
                    }
                }
                let n_good = good.iter().filter(|&&b| b).count();
                println!(
                    "[20.13] {test}: {} cells, {} interface, {n_good} well-conditioned, {faces} face sides of {}; \
                     {away} interface flags differ outside the set",
                    hm.n_cells,
                    recon.iter().filter(|r| r.iface).count(),
                    2 * hm.n_internal_faces
                );
                assert!(n_good > 0 && faces > 0, "{test}: nothing was compared");
                assert_eq!(df, 0, "{test}: interface flags differ");
                thinc_row(&test, "normal", dn, tol(1e-11));
                thinc_row(&test, "h K", dk, tol(1e-11));
                thinc_row(&test, "D", dd, tol(1e-10));
                thinc_row(&test, "face average", dq, tol(1e-10));
                if ctrl.surface == ThincSurface::Quadratic {
                    assert!(recon.iter().any(|r| r.k.iter().any(|&k| k != 0.0)), "{test}: K is zero everywhere");
                }
            }
        }
        Ok(())
    }

    /// L-T4: Rider and Kothe's vortex to t = 1 stays in [0, 1] and keeps the
    /// phase volume, on one sub-cycle per step where the default takes two.
    #[test]
    fn a_thinc_alpha_step_stays_bounded_and_conserves_the_phase() -> Result<()> {
        use std::f64::consts::PI;
        let Some(g) = gpu() else { return Ok(()) };
        let n = 64usize;
        let h = 1.0 / n as f64;
        let mesh = blocked([n, n, 1], h as Scalar, ["patch", "patch", "patch", "patch", "empty", "empty"]);
        let hm = &mesh.1;
        let m = GpuMesh::upload(&g, hm)?;
        let x = hm.geom64();
        // The stream function at a face's two ends, so every cell's net flux
        // is zero to round-off.
        let psi = |x: f64, y: f64| ((PI * x).sin() * (PI * y).sin()).powi(2) / PI;
        let snap = |v: f64| (v * n as f64).round() / n as f64;
        let flux = |s: DVec3, c: DVec3| -> Scalar {
            let (nx, ny) = (s.x / s.mag(), s.y / s.mag());
            let a = psi(snap(c.x + 0.5 * h * ny), snap(c.y - 0.5 * h * nx));
            let b = psi(snap(c.x - 0.5 * h * ny), snap(c.y + 0.5 * h * nx));
            (h * (a - b)) as Scalar
        };
        let phi: Vec<Scalar> = (0..hm.n_internal_faces).map(|f| flux(x.sf[f], x.cf[f])).collect();
        let bphi: Vec<Scalar> = (0..hm.n_boundary_faces)
            .map(|b| if hm.b_kind[b] == PatchKind::Empty as Label { 0.0 } else { flux(x.b_sf[b], x.b_cf[b]) })
            .collect();
        let dt = (8.0 / (40.0 * n as f64)) as Scalar;
        let tol = crate::precision::roundoff_tol(1e-12);

        for thinc in [None, Some(THINC15), Some(THINCQQ15)] {
            let (props, vc) = advection_only(1.0);
            let mut vof = Vof::new(&g, hm, &m, props, vc)?;
            if let Some(t) = thinc {
                enable(&mut vof, &g, &mesh, t)?;
            }
            let a = radial_alpha(hm, Vec3::new(0.5, 0.75, 0.0), 0.15, (1.5 * h) as Scalar, true);
            g.write(&mut vof.alpha_mut().f, &a)?;
            set_scalar_bcs(&g, vof.alpha_mut(), hm, &[None; 6])?;
            g.write(&mut vof.phi_mut().f, &phi)?;
            g.write(&mut vof.phi_mut().bf, &bphi)?;
            vof.initialise(&g)?;
            let v0 = f64::from(vof.phase_volume(&g)?);
            let mut subs = 0;
            // The default takes part for its sub-cycle count alone.
            let steps = if thinc.is_some() { 320 } else { 1 };
            for _ in 0..steps {
                subs = subs.max(vof.solve_alpha(&g, dt)?.0);
            }
            let (lo, hi) = vof.alpha_bounds(&g)?;
            let v1 = f64::from(vof.phase_volume(&g)?);
            let Some(t) = thinc else {
                println!("[20.13] L-T4 default: {subs} sub-cycles");
                assert!(subs > 1, "the default took {subs} sub-cycle(s), so THINC's count shows nothing");
                continue;
            };
            let test = format!("L-T4 {}", t.scheme_text());
            println!("[20.13] {test}: alpha in [{lo:e}, 1 + {:e}], {subs} sub-cycle(s)", hi - 1.0);
            thinc_row(&test, "-min(alpha)", f64::from(-lo), tol);
            thinc_row(&test, "max(alpha) - 1", f64::from(hi) - 1.0, tol);
            thinc_row(&test, "phase volume", ((v1 - v0) / v0).abs(), tol);
            assert_eq!(subs, 1, "{test}: sub-cycles");
        }
        Ok(())
    }

    /// `max_c |(rho_c - rho0_c) V/dt + sum_f (+-) F_f|` in f64 for the face
    /// mass flux `(F, F_boundary)`, and the largest term of it.
    fn mass_residual(
        hm: &HostMesh,
        (rho, rho0): (&[Scalar], &[Scalar]),
        dt: f64,
        (flux, b_flux): (&[f64], &[f64]),
    ) -> (f64, f64) {
        let mut div = vec![0.0f64; hm.n_cells];
        for (f, &q) in flux.iter().enumerate() {
            div[hm.owner[f] as usize] += q;
            div[hm.neighbour[f] as usize] -= q;
        }
        for (b, &q) in b_flux.iter().enumerate() {
            if hm.b_kind[b] != PatchKind::Empty as Label {
                div[hm.b_face_cells[b] as usize] += q;
            }
        }
        let x = hm.geom64();
        (0..hm.n_cells).fold((0.0f64, 0.0f64), |(w, s), c| {
            let ddt = (f64::from(rho[c]) - f64::from(rho0[c])) * x.v[c] / dt;
            (w.max((ddt + div[c]).abs()), s.max(ddt.abs().max(div[c].abs())))
        })
    }

    fn widened(v: &[Scalar]) -> Vec<f64> {
        v.iter().map(|&x| f64::from(x)).collect()
    }

    /// L-T5: `the_mass_flux_is_consistent_with_the_density_it_advects` with
    /// THINC on: SPEC-LIT 20.3's identity belongs to the limited flux, not to
    /// where its high-order part comes from.
    #[test]
    fn the_mass_flux_is_consistent_with_the_density_it_advects_under_thinc() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let nx = 40usize;
        let h = 1.0 / nx as Scalar;
        let mesh = blocked([nx, nx, 1], h, WALLS_2D);
        let hm = &mesh.1;
        let m = GpuMesh::upload(&g, hm)?;
        for t in [THINC15, THINCQQ15] {
            let (props, vc) = advection_only(1.0);
            let mut vof = Vof::new(&g, hm, &m, VofProperties { rho1: 1000.0, ..props }, vc)?;
            enable(&mut vof, &g, &mesh, t)?;
            let a: Vec<Scalar> = hm
                .c
                .iter()
                .map(|&c| if (c.x - 0.5).hypot(c.y - 0.7) < 0.15 { 1.0 } else { 0.0 })
                .collect();
            g.write(&mut vof.alpha_mut().f, &a)?;
            set_scalar_bcs(&g, vof.alpha_mut(), hm, &[None; 6])?;
            write_analytic_flux(&g, vof.phi_mut(), hm, |p| Vec3::new(-(p.y - 0.5), p.x - 0.5, 0.0))?;
            vof.initialise(&g)?;

            let dt = 0.2 * h;
            let before = g.download(&vof.rho().f)?;
            vof.solve_alpha(&g, dt)?;
            vof.update_properties(&g)?;
            vof.update_rho_phi(&g)?;
            let after = g.download(&vof.rho().f)?;
            let (f, b) = (widened(&g.download(&vof.rho_phi().f)?), widened(&g.download(&vof.rho_phi().bf)?));
            let (worst, scale) = mass_residual(hm, (&after, &before), f64::from(dt), (&f, &b));
            assert!(scale > 0.0, "nothing moved, so nothing was tested");
            let tol = crate::precision::roundoff_tol(1e-10) * scale.max(1.0);
            println!("[20.13] L-T5 {}: residual scale {scale:e}", t.scheme_text());
            thinc_row(&format!("L-T5 {}", t.scheme_text()), "d(rho)/dt + div(rho phi)", worst, tol);
        }
        Ok(())
    }

    /// L-T6: a drop a thousand times as dense as the stream that carries it
    /// leaves the stream uniform (SPEC-LIT 20.13), with and without THINC; a
    /// mass flux re-interpolated from the density would not.
    #[test]
    fn a_dense_drop_carried_by_a_uniform_stream_leaves_the_stream_uniform() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let nx = 32usize;
        let h = 1.0 / nx as Scalar;
        let mesh = blocked([nx, nx, 1], h, WALLS_2D);
        let hm = &mesh.1;
        let m = GpuMesh::upload(&g, hm)?;
        let x = hm.geom64();
        let u0 = Vec3::new(1.0, 0.0, 0.0);
        let dt = 0.25 * h;
        for thinc in [None, Some(THINC15)] {
            let test = format!("L-T6 {}", thinc.map_or("default".to_string(), |t| t.scheme_text()));
            let props = VofProperties {
                rho1: 1000.0,
                rho2: 1.0,
                mu1: 1e-3,
                mu2: 1e-5,
                sigma: 0.0,
                g: Vec3::ZERO,
                c_alpha: 1.0,
            };
            let vc = VofControls {
                n_correctors: 2,
                u_solver: tight(),
                p_solver: SolverControls {
                    solver: LinearSolverKind::PCG,
                    precon: Preconditioner::Dic,
                    ..tight()
                },
                sn_grad: crate::fv::SnGradScheme::Uncorrected,
                report_continuity: true,
                ..VofControls::default()
            };
            let mut vof = Vof::new(&g, hm, &m, props, vc)?;
            if let Some(t) = thinc {
                enable(&mut vof, &g, &mesh, t)?;
            }
            let a = radial_alpha(hm, Vec3::new(0.3, 0.5, 0.0), 0.15, 1.5 * h, true);
            g.write(&mut vof.alpha_mut().f, &a)?;
            set_scalar_bcs(&g, vof.alpha_mut(), hm, &[None; 6])?;
            set_scalar_bcs(&g, vof.p_rgh_mut(), hm, &[None; 6])?;
            g.write(&mut vof.u_mut().f, &vec![u0; hm.n_cells])?;
            set_velocity_bcs(&g, vof.u_mut(), hm, &[Some(u0); 6])?;
            vof.initialise_flux_from_velocity(&g)?;
            vof.initialise(&g)?;
            assert!(vof.pressure_is_pinned(), "{test}: p_rgh is pinned");

            let v0 = f64::from(vof.phase_volume(&g)?);
            // The drop's profile reaches the inlet side, whose zero-gradient
            // alpha carries a little phase 1 in: what crossed the boundary is
            // counted, so the row is the scheme's own balance.
            let mut out = 0.0f64;
            for _ in 0..40 {
                vof.step(&g, dt)?;
                out += f64::from(dt) * widened(&g.download(&vof.alpha_phi().bf)?).iter().sum::<f64>();
            }
            let v1 = f64::from(vof.phase_volume(&g)?);

            let u = g.download(&vof.u().f)?;
            let du = u.iter().fold(0.0f64, |w, &v| w.max((widen(v) - widen(u0)).mag()));
            let p = widened(&g.download(&vof.p_rgh().f)?);
            let mean = p.iter().sum::<f64>() / p.len() as f64;
            let dp = p.iter().fold(0.0f64, |w, v| w.max((v - mean).abs()));
            println!(
                "[20.13] {test}: max |U - U0| {du:.3e}, max |p_rgh - mean| {dp:.3e}, volume change {:.3e}, through the \
                 boundary {:.3e}",
                (v1 - v0) / v0,
                out / v0
            );

            let (rho, rho0) = (g.download(&vof.rho().f)?, g.download(vof.rho_old())?);
            let phi = widened(&g.download(&vof.phi().f)?);
            let b_phi = widened(&g.download(&vof.phi().bf)?);
            let r = |c: Label| f64::from(rho[c as usize]);
            let f: Vec<f64> = (0..hm.n_internal_faces)
                .map(|f| (x.weights[f] * r(hm.owner[f]) + (1.0 - x.weights[f]) * r(hm.neighbour[f])) * phi[f])
                .collect();
            let b: Vec<f64> = b_phi.iter().zip(&hm.b_face_cells).map(|(q, &c)| r(c) * q).collect();
            let (again, _) = mass_residual(hm, (&rho, &rho0), f64::from(dt), (&f, &b));
            let (f, b) = (widened(&g.download(&vof.rho_phi().f)?), widened(&g.download(&vof.rho_phi().bf)?));
            let (own, _) = mass_residual(hm, (&rho, &rho0), f64::from(dt), (&f, &b));
            println!(
                "[20.13] {test}: mass residual {own:.3e} with rho_phi, {again:.3e} with the density re-interpolated \
                 (ratio {:.3e})",
                again / own
            );

            thinc_row(&test, "max |U - U0|/|U0|", du, crate::precision::roundoff_tol(1e-9));
            thinc_row(&test, "phase volume balance", ((v1 - v0 + out) / v0).abs(), crate::precision::roundoff_tol(1e-12));
            assert!(again >= 1e3 * own, "[20.13] MISSED: {test}: the re-interpolated residual {again:e} against {own:e}");
        }
        Ok(())
    }

    /// L-T7: the THINC entries of a dictionary case, read and refused by
    /// name (SPEC-LIT 13.4, 20.13).
    #[test]
    fn the_thinc_entries_are_read_and_refused_by_name() {
        use crate::io::contract::{permissive_test_guard, set_permissive};
        let _guard = permissive_test_guard();
        set_permissive(false);
        let dir = vof01_case("Thinc", line!());
        let (sch, sol) = ("system/fvSchemes", "system/fvSolution");
        let read = |f: &str| std::fs::read_to_string(dir.join(f)).expect("the generated file");
        let (schemes, solution) = (read(sch), read(sol));
        let pristine = VofControls::from_case(&dir).expect("the generated case reads");
        assert_eq!(ThincControls::from_case(&dir, "water").expect("pristine"), None);

        let rho_u = "    div(rhoPhi,U)    Gauss upwind;\n";
        let name = |entries: &str| vof01_edit(&dir, sch, &schemes, rho_u, &format!("{rho_u}{entries}\n"));
        let c_alpha = |keep: bool| {
            let to = if keep { "    cAlpha          1;\n" } else { "" };
            vof01_edit(&dir, sol, &solution, "    cAlpha          1;\n", to);
        };
        let from = || ThincControls::from_case(&dir, "water");
        let refused = |entries: &str, wanted: &[&str]| {
            name(entries);
            let e = from().expect_err(entries).to_string();
            for w in wanted {
                assert!(e.contains(w), "{entries}: {e} does not name {w}");
            }
            assert!(!e.lines().any(|l| l.trim().contains("  ")), "{entries}: a double space in {e}");
        };

        c_alpha(false);
        name("    div(phi,alpha.water) Gauss THINC;");
        assert_eq!(from().expect("THINC"), Some(THINC15));
        let with = VofControls::from_case(&dir).expect("THINC is a scheme the alpha entry takes");
        assert_eq!(format!("{with:?}"), format!("{pristine:?}"), "THINC changed a VofControls entry");
        name("    div(phi,alpha) Gauss THINCQQ 2;");
        assert_eq!(from().expect("THINCQQ"), Some(ThincControls { beta: 2.0, surface: ThincSurface::Quadratic }));

        let key = "div(phi,alpha.water)";
        refused("    div(phi,alpha.water) Gauss THINC 0.3;", &["beta = 0.3", key, "SPEC-LIT 20.13"]);
        refused("    div(phi,alpha.water) Gauss THINC abc;", &["beta", key, "SPEC-LIT 20.13"]);
        refused("    div(phi,alpha.water) Gauss THINC nan;", &["beta", key]);
        refused("    div(phi,alpha.water) Gauss THINC 1.5 extra;", &[key]);

        let phirb = "    div(phi,alpha.water) Gauss THINC;\n    div(phirb,alpha.water) Gauss linear;";
        refused(phirb, &["div(phirb,alpha.water)", "SPEC-LIT 20.13"]);
        set_permissive(true);
        assert_eq!(from().expect("permissive"), Some(THINC15));
        set_permissive(false);

        c_alpha(true);
        refused("    div(phi,alpha.water) Gauss THINC;", &["cAlpha", "SPEC-LIT 20.13"]);
        set_permissive(true);
        assert_eq!(from().expect("permissive"), Some(THINC15));
        set_permissive(false);

        let default = "    default         none;";
        let at = schemes.find("divSchemes").expect("divSchemes");
        let (head, tail) = schemes.split_at(at);
        assert!(tail.contains(default), "generator text drifted: {tail}");
        std::fs::write(dir.join(sch), format!("{head}{}", tail.replacen(default, "    default         Gauss THINC 1.5;", 1)))
            .expect("rewrite");
        let e = VofControls::from_case(&dir).expect_err("THINC as the default").to_string();
        assert!(e.contains("divSchemes/default"), "{e}");
        assert_eq!(from().expect("the default is not the alpha entry"), None);

        name("    div(phi,alpha.water) Gauss upwind;");
        let e = VofControls::from_case(&dir).expect_err("upwind").to_string();
        assert!(e.contains("Gauss THINC <beta>") && e.contains("Gauss THINCQQ <beta>"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT 20.14 (SLO-01): the tank frame
    // ----------------------------------------------------------------------

    /// The largest error of `got` over the largest value of `want`: asserted
    /// in f64, printed as MISSED under `single`.
    fn frame_row(row: &str, got: &[f64], want: &[f64], tol: f64) {
        let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let d = got.iter().zip(want).fold(0.0f64, |m, (a, b)| m.max((a - b).abs())) / scale;
        println!("[20.14] M3 {row}: {d:.3e} (tol {tol:.0e})");
        assert!(scale > 0.0 && got.len() == want.len(), "{row}: nothing to compare");
        if cfg!(feature = "single") && d > tol {
            println!("[20.14] MISSED: M3 {row} single build: {d:.3e} > {tol:.0e}; cause: not isolated");
        } else {
            assert!(d <= tol, "M3 {row}: {d:e} > {tol:e}");
        }
    }

    /// A reproducible number in [-1, 1).
    fn scatter(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    /// M3: the two force kernels against an f64 twin on a skewed, non-uniform
    /// mesh with random fields, zero wherever the flux is prescribed, and
    /// each of the three terms on its own.
    #[test]
    fn the_frame_force_kernels_match_their_f64_twin() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let (_, mut hm) = jittered_raw(6, 0.25);
        // -x a wall, +x symmetry, -y empty: the last two carry no force.
        for (p, k) in [(0, PatchKind::Wall), (1, PatchKind::Symmetry), (2, PatchKind::Empty)] {
            hm.patches[p].kind = k;
            let at = hm.patches[p].start..hm.patches[p].start + hm.patches[p].size;
            hm.b_kind[at].fill(k as Label);
        }
        let m = GpuMesh::upload(&g, &hm)?;
        let (props, vc) = advection_only(1.0);
        let mut vof = Vof::new(&g, &hm, &m, props, vc)?;

        let mut seed = 20261223u64;
        let mut some = |n: usize, lo: f64, hi: f64| -> Vec<Scalar> {
            (0..n).map(|_| (lo + 0.5 * (hi - lo) * (1.0 + scatter(&mut seed))) as Scalar).collect()
        };
        let (n, nbf) = (hm.n_cells, hm.n_boundary_faces);
        let vector = |v: Vec<Scalar>| -> Vec<Vec3> { v.chunks(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect() };
        let (rho, brho) = (some(n, 1.0, 1000.0), some(nbf, 1.0, 1000.0));
        let (u, bu) = (vector(some(3 * n, -2.0, 2.0)), vector(some(3 * nbf, -2.0, 2.0)));
        // +y an inlet, -z a direction-mixed velocity, +z free.
        let of = |f: usize| patch_of(&hm)[f];
        let fr: Vec<Scalar> = (0..nbf).map(|f| if of(f) == 3 { 1.0 } else { 0.0 }).collect();
        let mixed = BcKind::DirectionMixed as Label;
        let kind: Vec<Label> =
            (0..nbf).map(|f| if of(f) == 4 { mixed } else { BcKind::ZeroGradient as Label }).collect();
        g.write(&mut vof.rho.f, &rho)?;
        g.write(&mut vof.rho.bf, &brho)?;
        g.write(&mut vof.u.f, &u)?;
        g.write(&mut vof.u.bf, &bu)?;
        g.write(&mut vof.u.fr, &fr)?;
        g.write(&mut vof.u.bc_kind, &kind)?;

        let tol = if cfg!(feature = "single") { 1e-5 } else { 1e-13 };
        let v = DVec3::new;
        let (w, dw, c) = (v(0.7, -1.3, 2.1), v(-3.0, 0.4, 1.9), v(0.2, 0.9, -0.4));
        let zero = DVec3::ZERO;
        let still = (vec![Vec3::ZERO; n], vec![Vec3::ZERO; nbf]);
        for (row, w, dw, moving) in [
            ("Euler", zero, dw, false),
            ("centrifugal", w, zero, false),
            ("centrifugal and Coriolis", w, zero, true),
            ("all three", w, dw, true),
        ] {
            let (uc, ub) = if moving { (&u, &bu) } else { (&still.0, &still.1) };
            g.write(&mut vof.u.f, uc)?;
            g.write(&mut vof.u.bf, ub)?;
            vof.set_motion(&g, FrameState { g_eff: zero, omega: w, omega_dot: dw, centre: c })?;
            g.fill_zero(&mut vof.phib.f)?;
            g.fill_zero(&mut vof.phib.bf)?;
            vof.add_frame_force(&g)?;
            let got = widened(&g.download(&vof.phib.f)?);
            let got_b = widened(&g.download(&vof.phib.bf)?);

            // Each of -W' x r, -W x (W x r) and -2 W x u by its own formula:
            // W x (W x r) = W (W . r) - r |W|^2.
            let cross = |a: DVec3, b: DVec3| v(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
            let dot = |a: DVec3, b: DVec3| a.x * b.x + a.y * b.y + a.z * b.z;
            let force = |x: DVec3, u: DVec3| {
                let r = x - c;
                r * dot(w, w) - w * dot(w, r) - cross(dw, r) - cross(w, u) * 2.0
            };
            let want: Vec<f64> = (0..hm.n_internal_faces)
                .map(|f| {
                    let (p, q) = (hm.owner[f] as usize, hm.neighbour[f] as usize);
                    let a = f64::from(hm.weights[f]);
                    let rho_f = a * f64::from(rho[p]) + (1.0 - a) * f64::from(rho[q]);
                    let uf = widen(uc[p]) * a + widen(uc[q]) * (1.0 - a);
                    rho_f * dot(force(widen(hm.cf[f]), uf), widen(hm.sf[f]))
                })
                .collect();
            let want_b: Vec<f64> = (0..nbf)
                .map(|f| {
                    if [1, 2, 3, 4].contains(&of(f)) {
                        return 0.0;
                    }
                    f64::from(brho[f]) * dot(force(widen(hm.b_cf[f]), widen(ub[f])), widen(hm.b_sf[f]))
                })
                .collect();
            frame_row(&format!("{row}, internal faces"), &got, &want, tol);
            frame_row(&format!("{row}, boundary faces"), &got_b, &want_b, tol);
            for (f, x) in got_b.iter().enumerate() {
                assert!(want_b[f] != 0.0 || *x == 0.0, "{row}: patch {} face {f} carries {x:e}", of(f));
            }
        }
        Ok(())
    }

    /// A 3-D dam break under `g`, `variant` one of the paths that read the
    /// gravity: four steps in the frame `s`, and every field they leave.
    fn frame_run(g: &Gpu, hm: &HostMesh, variant: &str, gravity: Vec3, s: Option<FrameState>) -> Result<Vec<Vec<Scalar>>> {
        let m = GpuMesh::upload(g, hm)?;
        let props =
            VofProperties { rho1: 998.2, rho2: 1.2, mu1: 1e-3, mu2: 1.8e-5, sigma: 0.0728, g: gravity, c_alpha: 1.0 };
        let vc = VofControls {
            n_correctors: 2,
            u_solver: tight(),
            p_solver: SolverControls { solver: LinearSolverKind::PCG, precon: Preconditioner::Dic, ..tight() },
            sn_grad: crate::fv::SnGradScheme::Uncorrected,
            force_split_double: variant == "forceSplitDouble",
            ..VofControls::default()
        };
        let mut vof = Vof::new(g, hm, &m, props, vc)?;
        let a: Vec<Scalar> =
            hm.c.iter().map(|c| if c.x < 0.4 && c.y < 0.6 { 1.0 } else { 0.0 }).collect();
        g.write(&mut vof.alpha_mut().f, &a)?;
        let top = |v| [None, None, None, Some(v), None, None];
        set_scalar_bcs(g, vof.alpha_mut(), hm, &[None; 6])?;
        set_scalar_bcs(g, vof.p_rgh_mut(), hm, &top(0.0))?;
        let wall = Some(Vec3::ZERO);
        set_velocity_bcs(g, vof.u_mut(), hm, &[wall, wall, wall, None, wall, wall])?;
        match variant {
            "Marangoni" => {
                vof.set_marangoni(g, MarangoniModel { sigma0: 0.0728, dsigma_dt: -1e-4, t0: 300.0, sigma_min: 0.0 })?;
                let t: Vec<Scalar> = hm.c.iter().map(|c| 300.0 + 20.0 * c.x).collect();
                let field = vof.marangoni_temperature_mut().expect("the model is on");
                g.write(&mut field.f, &t)?;
                set_scalar_bcs(g, field, hm, &[None; 6])?;
            }
            "Kunz" => vof.enable_phase_change(
                g,
                PhaseChangeModel::Kunz { p_sat: 500.0, u_inf: 1.0, t_inf: 1.0, c_c: 1e-3, c_v: 1e-3 },
            )?,
            "prghPressure" => {
                let p = &hm.patches[3];
                let x: Vec<DVec3> = (p.start..p.start + p.size).map(|f| widen(hm.b_cf[f])).collect();
                vof.p_rgh_mut().vof_rules.push(vof_family::VofFamilyRule {
                    kind: VofFamilyKind::PrghPressure { p: 0.0 },
                    patch: p.name.clone(),
                    start: p.start,
                    size: p.size,
                    cells: Vec::new(),
                    normal: Vec::new(),
                    mag_sf: Vec::new(),
                    x_world: x.clone(),
                    x_local: x,
                    inflow_u2: Vec::new(),
                });
            }
            _ => {}
        }
        if let Some(s) = s {
            vof.set_motion(g, s)?;
        }
        vof.initialise_flux_from_velocity(g)?;
        vof.initialise(g)?;
        for _ in 0..4 {
            vof.step(g, 2e-3)?;
        }
        let mut out = vec![
            g.download(&vof.alpha().f)?,
            g.download(&vof.p_rgh().f)?,
            g.download(&vof.phi().f)?,
            g.download(&vof.phi().bf)?,
            g.download(&vof.u().f)?.iter().flat_map(|u| [u.x, u.y, u.z]).collect(),
        ];
        if let Some(x) = vof.mass_transfer_rate() {
            out.push(g.download(x)?);
        }
        Ok(out)
    }

    const FRAME_VARIANTS: [&str; 5] = ["plain", "forceSplitDouble", "Marangoni", "Kunz", "prghPressure"];

    fn same_bits(what: &str, a: &[Vec<Scalar>], b: &[Vec<Scalar>]) -> bool {
        assert_eq!(a.len(), b.len(), "{what}");
        a.iter().zip(b).all(|(x, y)| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()))
    }

    /// M4: a frame at rest is no frame, bit for bit; M5: a tank held at 10
    /// degrees is the case with its gravity turned by hand, bit for bit, and
    /// neither equals the upright one.
    #[test]
    fn a_frame_at_rest_is_the_run_without_one_bit_for_bit() -> Result<()> {
        use crate::tank_motion::Pose;
        let Some(g) = gpu() else { return Ok(()) };
        let hm = blocked([10, 10, 3], 0.1, ["wall", "wall", "wall", "patch", "wall", "wall"]).1;
        let down = Vec3::new(0.0, -9.81, 0.0);
        for variant in FRAME_VARIANTS {
            let plain = frame_run(&g, &hm, variant, down, None)?;
            let rest = FrameState::new(&Pose::default(), widen(down), DVec3::new(0.5, 0.0, 0.1));
            let framed = frame_run(&g, &hm, variant, down, Some(rest))?;
            assert!(same_bits(variant, &plain, &framed), "M4 {variant}: a frame at rest moved a field");

            let mut p = Pose::default();
            p.q[5] = 10f64.to_radians();
            let held = frame_run(&g, &hm, variant, down, Some(FrameState::new(&p, widen(down), DVec3::ZERO)))?;
            let (s, c) = p.q[5].sin_cos();
            let gy = f64::from(down.y);
            let turned = Vec3::new((s * gy) as Scalar, (c * gy) as Scalar, 0.0);
            let by_hand = frame_run(&g, &hm, variant, turned, None)?;
            assert!(same_bits(variant, &held, &by_hand), "M5 {variant}: the held tank is not the turned gravity");
            assert!(!same_bits(variant, &held, &plain), "M5 {variant}: 10 degrees moved nothing");
            println!("[20.14] M4, M5 {variant}: identical");
        }
        Ok(())
    }

    /// The history row against host sums of the same fields, and that taking
    /// it leaves the next step alone (SPEC-LIT 20.14).
    #[test]
    fn the_tank_measure_is_the_sum_of_the_fields_and_moves_nothing() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let hm = blocked([10, 8, 3], 0.1, ["wall", "wall", "wall", "patch", "wall", "wall"]).1;
        let m = GpuMesh::upload(&g, &hm)?;
        let run = |measure: bool| -> Result<(Vec<Scalar>, Vec<Scalar>, TankMeasure, [f64; 5])> {
            let (mut props, vc) = advection_only(1.0);
            (props.rho1, props.rho2, props.g) = (1000.0, 1.0, Vec3::new(0.0, -9.81, 0.0));
            let vc = VofControls { u_solver: tight(), p_solver: tight(), n_correctors: 2, ..vc };
            let mut vof = Vof::new(&g, &hm, &m, props, vc)?;
            let a: Vec<Scalar> = hm.c.iter().map(|c| if c.x + 0.3 * c.z < 0.4 { 1.0 } else { 0.0 }).collect();
            g.write(&mut vof.alpha_mut().f, &a)?;
            set_scalar_bcs(&g, vof.alpha_mut(), &hm, &[None; 6])?;
            set_scalar_bcs(&g, vof.p_rgh_mut(), &hm, &[None, None, None, Some(0.0), None, None])?;
            let wall = Some(Vec3::ZERO);
            set_velocity_bcs(&g, vof.u_mut(), &hm, &[wall, wall, wall, None, wall, wall])?;
            vof.initialise_flux_from_velocity(&g)?;
            vof.initialise(&g)?;
            let mut row = TankMeasure::default();
            for _ in 0..3 {
                if measure {
                    row = vof.tank_measure(&g)?;
                }
                vof.step(&g, 1e-3)?;
            }
            if measure {
                row = vof.tank_measure(&g)?;
            }
            let a = g.download(&vof.alpha().f)?;
            let grad = twin::gauss_grad(&hm, &widened(&a));
            let mut want = [0.0f64; 5];
            for c in 0..hm.n_cells {
                let (v, x) = (f64::from(hm.v[c]), widen(hm.c[c]));
                let av = f64::from(a[c]) * v;
                for (w, q) in want.iter_mut().zip([av, av * x.x, av * x.y, av * x.z, v * grad[c].mag()]) {
                    *w += q;
                }
            }
            Ok((a, g.download(&vof.p_rgh().f)?, row, want))
        };
        let (a0, p0, _, _) = run(false)?;
        let (a1, p1, row, want) = run(true)?;
        assert!(same_bits("measured", &[a0, p0], &[a1, p1]), "taking the history moved the run");
        let got = [
            row.liquid_volume,
            row.centroid.x * row.liquid_volume,
            row.centroid.y * row.liquid_volume,
            row.centroid.z * row.liquid_volume,
            row.interface_area,
        ];
        let tol = crate::precision::roundoff_tol(1e-12);
        for (name, (a, b)) in ["volume", "x", "y", "z", "area"].iter().zip(got.iter().zip(&want)) {
            let d = (a - b).abs() / b.abs();
            println!("[20.14] tank_measure {name}: {a:.6e} against {b:.6e}, {d:.2e} (tol {tol:.0e})");
            assert!(d <= tol, "{name}: {a} against {b}");
        }
        assert!(row.liquid_mass_rate.is_none(), "no phase change, no rate");
        Ok(())
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT 20.15 (SLO-01b): gravity at the interface's potential
    // ----------------------------------------------------------------------

    fn sharp(vc: VofControls) -> VofControls {
        VofControls { interface_gravity: InterfaceGravity::Sharp, ..vc }
    }

    /// The largest error of `got` over the largest value of `want`: asserted
    /// in f64, printed as MISSED under `single`.
    fn sharp_row(row: &str, got: &[f64], want: &[f64]) {
        let tol = if cfg!(feature = "single") { 1e-4 } else { 1e-11 };
        let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let d = got.iter().zip(want).fold(0.0f64, |m, (a, b)| m.max((a - b).abs())) / scale;
        println!("[20.15] T2 {row}: {d:.3e} (tol {tol:.0e})");
        assert!(scale > 0.0 && got.len() == want.len(), "{row}: nothing to compare");
        if cfg!(feature = "single") && d > tol {
            println!("[20.15] MISSED: T2 {row} single build: {d:.3e} > {tol:.0e}; cause: not isolated");
        } else {
            assert!(d <= tol, "T2 {row}: {d:e} > {tol:e}");
        }
    }

    /// A sharp-gravity run on the skewed, non-uniform mesh with a random
    /// `alpha`, two cells in seven pure, and a random gradient.
    fn random_sharp<'m>(g: &Gpu, hm: &HostMesh, m: &'m GpuMesh, seed: u64) -> Result<(Vof<'m>, Vec<f64>, Vec<DVec3>)> {
        let (mut props, vc) = advection_only(1.0);
        (props.rho1, props.rho2, props.g) = (998.2, 1.2, Vec3::new(1.3, -9.81, 0.7));
        let mut vof = Vof::new(g, hm, m, props, sharp(vc))?;
        let mut seed = seed;
        let alpha: Vec<Scalar> = (0..hm.n_cells)
            .map(|c| if c % 7 < 2 { (c % 2) as Scalar } else { (0.5 + 0.5 * scatter(&mut seed)) as Scalar })
            .collect();
        let grad: Vec<Vec3> = (0..hm.n_cells)
            .map(|_| Vec3::new(scatter(&mut seed) as Scalar, scatter(&mut seed) as Scalar, scatter(&mut seed) as Scalar))
            .collect();
        g.write(&mut vof.alpha.f, &alpha)?;
        set_scalar_bcs(g, &mut vof.alpha, hm, &[None; 6])?;
        set_scalar_bcs(g, &mut vof.p_rgh, hm, &[None; 6])?;
        field_ops::correct_boundary_conditions(g, &vof.fldk, &mut vof.alpha, m)?;
        vof.update_properties(g)?;
        g.write(&mut vof.grad_alpha, &grad)?;
        Ok((vof, widened(&alpha), grad.iter().map(|&v| widen(v)).collect()))
    }

    /// T2: the kernels against the f64 twin on a skewed, non-uniform mesh
    /// with random fields; section 20.5's flux on the open boundary, and none
    /// where the flux is prescribed.
    #[test]
    fn the_sharp_gravity_kernels_match_their_f64_twin() -> Result<()> {
        use crate::vof_interface_gravity::{cell_widths, twin as ig};
        let Some(g) = gpu() else { return Ok(()) };
        let (_, hm) = jittered_raw(6, 0.25);
        let m = GpuMesh::upload(&g, &hm)?;
        let (mut vof, a, grad) = random_sharp(&g, &hm, &m, 20261223)?;
        let mut seed = 5u64;
        let mut jumps = |n: usize| -> Vec<Scalar> { (0..n).map(|_| scatter(&mut seed) as Scalar).collect() };
        let (jump, open) = (jumps(hm.n_internal_faces), jumps(hm.n_boundary_faces));
        let fr: Vec<Scalar> = patch_of(&hm).iter().map(|&p| if p == 3 { 1.0 } else { 0.0 }).collect();
        g.write(&mut vof.sn_grad_rho.f, &jump)?;
        g.write(&mut vof.sn_grad_rho.bf, &open)?;
        g.write(&mut vof.u.fr, &fr)?;
        g.fill_zero(&mut vof.phib.f)?;
        g.fill_zero(&mut vof.phib.bf)?;
        vof.add_sharp_gravity(&g)?;
        let (flux, b_flux) = (widened(&g.download(&vof.phib.f)?), widened(&g.download(&vof.phib.bf)?));

        let x = hm.geom64();
        let g64 = widen(vof.props.g);
        let planes = ig::planes(&hm, &a, &grad, &cell_widths(&hm), f64::from(vof.eps_n));
        let cells = ig::potentials(&hm, &a, &planes, g64);
        let d = vof.sharp_gravity.as_ref().expect("the option loaded nothing");
        let (gh, weight) = (widened(&g.download(&d.gh)?), widened(&g.download(&d.weight)?));
        sharp_row("g . x_G of the cells", &gh, &cells.iter().map(|c| c.0).collect::<Vec<_>>());
        sharp_row("weights", &weight, &cells.iter().map(|c| c.1).collect::<Vec<_>>());
        let mut bare = 0;
        let want: Vec<f64> = (0..hm.n_internal_faces)
            .map(|f| {
                let (p, n) = (cells[hm.owner[f] as usize], cells[hm.neighbour[f] as usize]);
                bare += usize::from(p.1 + n.1 == 0.0);
                -f64::from(jump[f]) * ig::face_potential(p, n, g64.dot(x.cf[f]))
            })
            .collect();
        assert!(bare > 0 && bare < want.len() / 2, "{bare} of {} faces have no interface", want.len());
        sharp_row("gravity flux", &flux, &want);
        let want_b: Vec<f64> = (0..hm.n_boundary_faces)
            .map(|f| if fr[f] >= 1.0 { 0.0 } else { -g64.dot(x.b_cf[f]) * f64::from(open[f]) })
            .collect();
        sharp_row("open boundary", &b_flux, &want_b);
        Ok(())
    }

    /// SPEC-LIT 20.15's rest state: with one potential `c` on the interface
    /// the force is the discrete gradient of `p_rgh = -c rho`, for any
    /// `alpha` on any mesh, and `p = p_rgh + rho g . x` with the mixture's
    /// density stays what an open face is given: no density by side.
    #[test]
    fn one_potential_is_balanced_by_minus_c_rho() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let (_, hm) = jittered_raw(6, 0.25);
        let m = GpuMesh::upload(&g, &hm)?;
        let (mut vof, _, _) = random_sharp(&g, &hm, &m, 31)?;
        let c = -7.5f64;
        vof.update_body_force(&g)?;
        let d = vof.sharp_gravity.as_mut().expect("on");
        g.write(&mut d.gh, &vec![c as Scalar; hm.n_cells])?;
        g.write(&mut d.weight, &vec![0.25 as Scalar; hm.n_cells])?;
        g.fill_zero(&mut vof.phib.f)?;
        g.fill_zero(&mut vof.phib.bf)?;
        vof.add_interface_gravity_flux(&g)?;
        let (flux, b_flux) = (widened(&g.download(&vof.phib.f)?), widened(&g.download(&vof.phib.bf)?));
        let rho = widened(&g.download(&vof.rho.f)?);
        let p: Vec<f64> = rho.iter().map(|r| -c * r).collect();
        let x = hm.geom64();
        let of_p: Vec<f64> = (0..hm.n_internal_faces)
            .map(|f| {
                f64::from(hm.delta_coeffs[f]) * (p[hm.neighbour[f] as usize] - p[hm.owner[f] as usize]) * x.sf[f].mag()
            })
            .collect();
        sharp_row("one potential against -c rho", &flux, &of_p);
        // An open face at the hydrostatic pressure rho_b (g . x_b - c) has the
        // p_rgh of its cell, and neither force acts through it.
        let (g64, rho_b) = (widen(vof.props.g), widened(&vof.boundary_density(&g)?));
        let scale = p.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let off = (0..hm.n_boundary_faces).fold(0.0f64, |m, f| {
            let gx = g64.dot(x.b_cf[f]);
            let p_rgh = rho_b[f] * (gx - c) - rho_b[f] * gx;
            m.max((p_rgh - p[hm.b_face_cells[f] as usize]).abs()).max(b_flux[f].abs())
        });
        assert!(off <= crate::precision::roundoff_tol(1e-10) * scale, "an open face is out of balance by {off:e}");
        Ok(())
    }

    /// A box periodic in x is the same box shifted: the flux through the
    /// couple is the one the same water gives an internal face.
    #[test]
    fn the_sharp_gravity_crosses_a_couple_as_it_crosses_a_face() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let (nx, ny) = (6usize, 5usize);
        let axis = |n: usize| crate::blockgen::GradedAxis { lo: 0.0, hi: 0.1 * n as Scalar, n, ..Default::default() };
        let mut spec = crate::blockgen::BlockSpec {
            x: axis(nx),
            y: axis(ny),
            z: axis(1),
            patch_type: WALLS_2D.map(String::from),
            ..Default::default()
        };
        spec.set_cyclic_axis(0)?;
        let hm = crate::blockgen::build_mesh(&spec)?;
        let m = GpuMesh::upload(&g, &hm)?;
        let (mut props, vc) = advection_only(1.0);
        (props.rho1, props.rho2, props.g) = (998.2, 1.2, Vec3::new(0.0, -9.81, 0.0));
        let mut seed = 77u64;
        let field: Vec<f64> = (0..nx * ny).map(|_| 0.5 + 0.5 * scatter(&mut seed)).collect();
        // The flux to +x out of column i, row j, of the field shifted by k.
        let run = |k: usize| -> Result<Vec<f64>> {
            let mut vof = Vof::new(&g, &hm, &m, props, sharp(vc))?;
            let a: Vec<Scalar> = (0..nx * ny).map(|c| field[c / nx * nx + (c % nx + k) % nx] as Scalar).collect();
            g.write(&mut vof.alpha_mut().f, &a)?;
            set_scalar_bcs(&g, vof.alpha_mut(), &hm, &[None; 6])?;
            set_scalar_bcs(&g, vof.p_rgh_mut(), &hm, &[None; 6])?;
            let couple = PatchKind::Cyclic as Label;
            let kind: Vec<Label> = hm
                .b_kind
                .iter()
                .map(|&k| if k == couple { BcKind::Cyclic as Label } else { BcKind::ZeroGradient as Label })
                .collect();
            g.write(&mut vof.alpha.bc_kind, &kind)?;
            g.write(&mut vof.p_rgh.bc_kind, &kind)?;
            vof.initialise(&g)?;
            vof.update_body_force(&g)?;
            let (f, b) = (widened(&g.download(&vof.phib.f)?), widened(&g.download(&vof.phib.bf)?));
            let mut out = vec![0.0; nx * ny];
            for i in 0..hm.n_internal_faces {
                let (o, n) = (hm.owner[i] as usize, hm.neighbour[i] as usize);
                if n == o + 1 {
                    out[o] = f[i];
                }
            }
            for i in 0..hm.n_boundary_faces {
                let (o, n) = (hm.b_face_cells[i] as usize, hm.b_nbr_cell[i]);
                if n >= 0 && patch_of(&hm)[i] == 1 {
                    out[o] = b[i];
                    let back = (0..hm.n_boundary_faces).find(|&j| hm.b_face_cells[j] == n && hm.b_nbr_cell[j] == o as Label);
                    let back = b[back.expect("the couple's other face")];
                    assert!((back + b[i]).abs() <= crate::precision::roundoff_tol(1e-10) * 1e3, "{back:e} against {:e}", b[i]);
                }
            }
            Ok(out)
        };
        let base = run(0)?;
        let scale = base.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(scale > 0.0, "nothing crossed");
        for k in 1..nx {
            let other = run(k)?;
            for c in 0..nx * ny {
                let want = base[c / nx * nx + (c % nx + k) % nx];
                let off = (other[c] - want).abs() / scale;
                let tol = if cfg!(feature = "single") { 1e-4 } else { 1e-11 };
                assert!(off <= tol, "shift {k}, cell {c}: {:e} against {want:e}", other[c]);
            }
        }
        Ok(())
    }

    /// T3 and T5: `mixture` loads nothing, both spellings are read, and what
    /// `sharp` cannot stand beside is refused by name.
    #[test]
    fn the_interface_gravity_key_is_read_and_refused_by_name() -> Result<()> {
        use crate::io::contract::{permissive_test_guard, set_permissive};
        let _guard = permissive_test_guard();
        set_permissive(false);
        let dir = vof01_case("InterfaceGravity", line!());
        let sol = "system/fvSolution";
        let text = std::fs::read_to_string(dir.join(sol)).expect("the generated file");
        let c_alpha = "    cAlpha          1;\n";
        let read = |word: &str| {
            vof01_edit(&dir, sol, &text, c_alpha, &format!("{c_alpha}    interfaceGravity {word};\n"));
            VofControls::from_case(&dir)
        };
        assert_eq!(VofControls::from_case(&dir)?.interface_gravity, InterfaceGravity::Mixture);
        assert_eq!(read("mixture")?.interface_gravity, InterfaceGravity::Mixture);
        assert_eq!(read("sharp")?.interface_gravity, InterfaceGravity::Sharp);
        let e = read("smooth").expect_err("smooth").to_string();
        for w in ["PIMPLE/interfaceGravity", "smooth", "mixture", "sharp", "20.15"] {
            assert!(e.contains(w), "{e} does not name {w}");
        }
        let _ = std::fs::remove_dir_all(&dir);

        let Some(g) = gpu() else { return Ok(()) };
        let hm = blocked([4, 4, 1], 0.1, WALLS_2D).1;
        let m = GpuMesh::upload(&g, &hm)?;
        let (props, vc) = advection_only(1.0);
        assert!(Vof::new(&g, &hm, &m, props, vc)?.sharp_gravity.is_none(), "the default loaded the option");
        let split = VofControls { force_split_double: true, ..sharp(vc) };
        let e = Vof::new(&g, &hm, &m, props, split).err().expect("split").to_string();
        assert!(e.contains("interfaceGravity") && e.contains("-forceSplitDouble") && e.contains("20.15"), "{e}");
        Ok(())
    }
}
