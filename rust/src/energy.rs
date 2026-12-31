// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! The low-Mach variable-density formulation and the energy equation -
//! `ofgpu SPEC-LIT.md` sections 25 and 26.
//!
//! Written from:
//!   R. G. Rehm, H. R. Baum, *J. Res. Natl. Bur. Stand.* 83 (1978) 297-308 -
//!     the pressure split `p = p0(t) + p~(x,t)`, the divergence constraint
//!     (S25.1) and the `p0` evolution equation (S25.2)
//!   J. Majda, J. A. Sethian, *Combust. Sci. Technol.* 42 (1985) 185 -
//!     background on the low-Mach filtering of acoustics this rests on
//!   the FDS Technical Reference Guide (McGrattan et al., NIST Special
//!     Publication 1018, public domain) - a local `reference/fds` clone,
//!     which this repository does not carry, was read and
//!     adapted for the SHAPE of the divergence constraint and the sealed/open
//!     `p0` bookkeeping; acknowledged here as SPEC-LIT S0 requires. No FDS
//!     *code* was copied - this module's assembly is built entirely out of
//!     ofgpu's own, already-tested `fv`/`timescheme` operators (S3, S13)
//!   S. V. Patankar, *Numerical Heat Transfer and Fluid Flow* (1980), S4.2 -
//!     the `S = S_u + S_p psi`, `S_p <= 0` linearisation the source registry
//!     hands to [`crate::fv::fvm_su`] / [`crate::fv::fvm_sp`]
//!   ofgpu `SPEC-LIT.md` S3 (the operators this assembly is built from), S9
//!     (the density-ratio buoyancy this module's gas state feeds), S13
//!     (`ddtSchemes`, S13.4's unsupported-setting contract) and S18 (the
//!     volumetric source registry pattern [`EnergySources`] specialises)
//!     and §93.5 (the Mach number a low-Mach run prints and refuses on);
//!   Jayatilleke, *Prog. Heat Mass Transfer* 1 (1969) 193-330 - the sublayer
//!     resistance correction to the thermal log law, SPEC-LIT S29.3
//!     ([`Self::set_thermal_wall`]; the law itself and its device kernel live
//!     in `crate::wallfunctions`/`cuda/wallfunctions.cu`, this module only
//!     owns the wall-BC wiring - which faces, and where in [`Energy::correct`]
//!     the triple gets rewritten)
//!   M. S. Day, J. B. Bell, *Combust. Theory Model.* 4 (2000) 535-556, DOI
//!     10.1088/1364-7830/4/4/309, eqs. (3) and (7) - the mixture molar mass
//!     in the equation of state and the molar-change term of the divergence
//!     constraint, SPEC-LIT 133.2 and 133.10 ([`GasMixture`],
//!     [`GasState::update_density_mixture`])
//! No GPL-licensed source was consulted.
//!
//! # What lives here, and what does not
//!
//! * [`GasProperties`] / [`GasState`] - S25: the ideal-gas density
//!   `rho = p0/(R_s T)` and the thermodynamic pressure `p0(t)`, sealed or
//!   open; with a [`GasMixture`], `rho = p0 W_mix(Y)/(R T)` and the
//!   constraint's molar-change term (SPEC-LIT 133.10).
//! * [`EnergySources`] - S18/S26: the registry every volumetric heat source
//!   pushes into - a heater, a porous zone, the dispersed phase's convective
//!   exchange. This module sums what is registered; it does not know how any
//!   of those numbers was computed, and that is what keeps every model that
//!   produces one out of this file entirely.
//! * [`Energy`] - S26: the temperature equation itself, `rho cp`-weighted,
//!   plus [`Energy::target_divergence`] - S25.1's `(div u)_target`, the ONE
//!   number the pressure equation needs from this module (SPEC-LIT S25.3:
//!   "SIMPLE/PISO change in ONE place").
//!
//! # Three *DESIGN* choices this v1 makes, stated up front
//!
//! **1. Momentum's own `ddt`/convection stay density-UNWEIGHTED.**
//! SPEC-LIT S25.3 gives the full compressible momentum equation
//! `rho Du/Dt = -grad p~ + (rho - rho_inf)g + ...` but then says the
//! SIMPLE/PISO loop changes "in ONE place": the pressure equation's source.
//! Taken literally, that means [`crate::momentum::Momentum`] itself needs no
//! `rho` weighting at all - only the pressure equation gains the target
//! divergence, exactly the seam `SPEC-LIT` names. That works out to be exact,
//! not approximate, in the one place it matters:
//!
//! ```text
//! rho/rho_inf = T_inf/T           (ideal gas, same p0, same W, at ANY p0(t))
//! ```
//!
//! so `(rho - rho_inf)g / rho_inf = g(T_inf/T - 1)` identically - not just as
//! `dT/T -> 0` - which is exactly [`crate::momentum::BuoyancyCoeffs`],
//! already implemented and tested. `crate::momentum::Momentum` is reused
//! completely unmodified; see `tests::buoyancy_matches_the_density_ratio_at_any_deltat`
//! below, which is `SPEC-LIT` S25.3's "show it in a test" line. The velocity
//! field's own inertia (`rho Du/Dt` proper) is therefore a leading-order
//! "anelastic" approximation in v1 - the physics S25.1's divergence
//! constraint on the PRESSURE equation captures (thermal expansion driving a
//! nonzero `div u`) is exactly what distinguishes this from the existing
//! Boussinesq-style buoyant solver (`ofgpu-buoyant`), and is not touched by
//! this simplification.
//!
//! **2. `Q` is S25.1's `Q`, complete - RESOLVED, and it was not free.**
//! Until SPEC-LIT S26.1 this module took `Q` to be exactly what
//! [`EnergySources`] had accumulated (a `sources[]` heat release, radiation's
//! `-div(q_r)`, the S35 thermostat) and left out the CONDUCTION term
//! `div(k_eff grad T)` that S25.1's own `Q` also names, on the argument that
//! it costs nothing for the decisive S25.2 sealed-box gate (a sealed box with
//! adiabatic walls has `integral(div(k_eff grad T)) dV = 0` exactly, by the
//! divergence theorem) and that folding it in needs an explicit
//! divergence-of-diffusive-flux operator. The note flagged the cost as being
//! to `p0`'s ramp on "a case with an actual imposed wall heat flux".
//!
//! It was not only `p0`. The SAME `Q` drives S25.1's `(div u)_target`, so an
//! incomplete `Q` prescribes the wrong dilatation, the converged mass flux
//! `Sum_f (rho phi)_f` is then NOT the zero that steady continuity requires,
//! and S3.1's bounded correction on the energy equation - which multiplies
//! that residual by the ABSOLUTE temperature - turns it into a first-order
//! energy-balance error. Measured on S32's resolved channel leg: the balance
//! was short by 0.0996 W of 3.2 W (+3.11 %) and closes to 2.8e-6 W
//! (+0.00009 %) when the term is folded in; the continuity floor falls from
//! 1.10e-7 to 6.7e-14. [`Self::update_conduction_source`] is the operator,
//! built out of [`fv::sn_grad_flux`] (the flux [`fv::fvm_laplacian`] already
//! assembles) and [`fv::fvc_div_surface`], so no new discretisation was
//! invented for it. SPEC-LIT S26.1 has the derivation and the four measured
//! candidate fixes, two of which are refutations.
//!
//! **3. The T-equation wall function - SPEC-LIT S29.3, the Jayatilleke
//! correction - is now implemented.** `crate::field::BcKind::ThermalWallFunction`
//! is the patch type that asks for it; [`Self::set_thermal_wall`] wires the
//! faces `T`'s own patch types name (SPEC-LIT S15.5's rule, extended to a
//! fifth field) onto a [`crate::wallfunctions::ThermalWallData`], and
//! [`Self::correct`] refreshes its Robin triple every outer iteration, right
//! after [`Self::update_k_eff`] and before [`Self::assemble`] - the log-law
//! sublayer resistance this crate's high-Re wall-function meshes were
//! missing (S26's original note, quoted for history: "the convective wall
//! function for temperature (Jayatilleke-type) is deferred"). A plain
//! fixed-T or fixed-flux wall is still exactly the generic S4 Robin triple
//! every other scalar in this crate uses, with [`flux_to_grad`] doing the one
//! conversion a fixed-flux wall needs (`g_ref = q_w/k_eff`); a case that never
//! calls [`Self::set_thermal_wall`] behaves exactly as before.
//!
//! **4. SPEC-LIT S59: this equation can be retargeted at S47.4's concatenated
//! fluid+solid thermal mesh, and it is OPT-IN.** [`Energy::attach_conjugate`]
//! is the only way in; until it is called, the `cht` field is `None` and
//! every statement S59 added is behind a `let Some(..) = .. else { return }`.
//! On that path not one kernel launch, not one arithmetic operation and not
//! one array read changes, which is the FIRST of the three things S59.5 owes
//! in place of S47.11's "energy.rs is not modified at all". The second is a
//! full-run bitwise comparison, and the third is that `ofgpu-validate`
//! re-runs that comparison live on every run. Retargeted, the equation is
//! S26's assembly with three elementwise blends and one mask (S59.1):
//! `rho cp -> rho_s c_s`, `k_eff|Sf| -> Dhat/Delta` and `phi -> 0` in the
//! solid half. The convective term then vanishes there in EVERY BIT, because
//! every convection kernel's contribution is a product with `phi_f` (S59.2) -
//! not to round-off, exactly.

use std::path::Path;

use cudarc::driver::{CudaFunction, PushKernelArg};

use crate::device::{cfg_for, DevBuf, Gpu, KernelSet};
use crate::error::{Error, Result};
use crate::field::{GpuScalarField, GpuSurfaceScalarField, GpuVectorField};
use crate::field_ops::{self, FieldKernels};
use crate::fv::{self, DivScheme, FvKernels, GradScheme, SnGradScheme};
use crate::io::case::SolverControls;
use crate::io::contract;
use crate::io::dict::FoamDict;
use crate::io::schemes::DivEntry;
use crate::ldu::GpuLduMatrix;
use crate::ldu_ops::{self, LduKernels};
use crate::cht::{Conduction, ConjugateInterfaces, InterfaceFlux, RegionKind, ThermalMesh};
use crate::lowmach_step_graph::StepEnd;
use crate::mesh::GpuMesh;
use crate::solver::{self, SolverKernels, SolverPerformance, SolverWorkspace};
use crate::step_graph::{self, number, number64, Left, Slot, Table};
use crate::timescheme::{Ddt, DdtScheme, TimeKernels};
use crate::wallfunctions::{ThermalWallData, WallFunctionCoeffs};
use crate::{Acc, Label, Scalar, Vec3};

// ==========================================================================
//  §37  The turbulent Prandtl number: constant, or Kays-Crawford
// ==========================================================================

/// Which closure supplies `Pr_t` in S26's `k_eff = k + rho cp nu_t/Pr_t` -
/// SPEC-LIT S37.
///
/// The DEFAULT is [`Self::Constant`], deliberately: every measurement this
/// project has recorded through its low-Mach driver was made with a single case-wide
/// `Pr_t`, and a default that changed would move all of them at once. A case
/// opts in by naming `KaysCrawford`; anything else is a S13.4 error naming
/// both spellings (see [`Self::parse`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrtModel {
    /// `Pr_t = Pr_t_inf` everywhere - [`GasProperties::pr_t`] as written.
    #[default]
    Constant,
    /// Kays-Crawford: `Pr_t` a function of the local turbulent Peclet number,
    /// rising to `2 Pr_t_inf` through the conduction sublayer - SPEC-LIT S37,
    /// [`kays_crawford_prt`].
    KaysCrawford,
}

impl PrtModel {
    /// The spelling a case file uses, and what [`Self::parse`] prints.
    pub fn name(self) -> &'static str {
        match self {
            Self::Constant => "constant",
            Self::KaysCrawford => "KaysCrawford",
        }
    }

    /// Every spelling a case may name, for a S13.4 menu.
    pub const NAMES: [&'static str; 2] = ["constant", "KaysCrawford"];

    /// SPEC-LIT S13.4: a recognised spelling selects the model; anything else
    /// is an error that NAMES the alternatives (`-permissive` substitutes
    /// `constant`, the default, and says so).
    ///
    /// `setting` is the dictionary entry as the user wrote it, so the message
    /// points at `physics.fluid.PrtModel` for a JSONC case and at
    /// `thermophysicalProperties/PrtModel` for an OpenFOAM one.
    pub fn parse(setting: &str, value: &str) -> Result<Self> {
        match value {
            "constant" | "Constant" => Ok(Self::Constant),
            "KaysCrawford" | "kaysCrawford" => Ok(Self::KaysCrawford),
            other => contract::unsupported(
                setting,
                other,
                &Self::NAMES,
                "constant (a single case-wide Pr_t)",
                Self::Constant,
            ),
        }
    }
}

/// Kays-Crawford's `C` - SPEC-LIT S37.1. Kays, *ASME J. Heat Transfer* 116
/// (1994) 284-295, and Kays & Crawford, *Convective Heat and Mass Transfer*,
/// 4th ed., ch. 13. Not a case setting: it is one of the two numbers that
/// define the correlation, and a case that wants a different one wants a
/// different correlation.
pub const KAYS_CRAWFORD_C: Scalar = 0.3;

/// `Pr_t(Pe_t)` - SPEC-LIT S37.1, evaluated in the rearranged form S37.2
/// derives, which is the SAME function and is the one that survives floating
/// point:
///
/// ```text
/// Pe_t = (nu_t/nu) Pr                       turbulent Peclet number
/// u    = 1/(C Pe_t sqrt(Pr_t_inf))
/// h(u) = (exp(-u) + u - 1)/u^2
/// Pr_t = Pr_t_inf / (1/2 + h(u))
/// ```
///
/// Both limits are one line in this form and are asserted as tests below:
/// `h(0) = 1/2` gives `Pr_t -> Pr_t_inf` as `Pe_t -> inf` (the free stream),
/// and `h(inf) = 0` gives `Pr_t -> 2 Pr_t_inf` as `Pe_t -> 0` (the conduction
/// sublayer).
///
/// Two branches, one at each end, both derived in S37.2 rather than tuned:
///
/// * `Pe_t` at or below the point where `2 C Pe_t sqrt(Pr_t_inf)` - the whole
///   correction to the limit - falls under [`Scalar::EPSILON`], including
///   `Pe_t = 0` exactly, returns `2 Pr_t_inf`. Without it `u` is `+inf`,
///   `u*u` is `+inf`, and `h` evaluates `inf/inf = NaN` at the one input a
///   resolved mesh's own wall face hands it.
/// * `u` small (`Pe_t` large) evaluates `h` by its Taylor series, because
///   `exp(-u) + u - 1` is a difference of numbers near 1 whose true value is
///   `u^2/2`: at `u = 1e-3` the direct form has already lost ten digits.
#[inline]
pub fn kays_crawford_prt(pe_t: Scalar, c: Scalar, pr_t_inf: Scalar) -> Scalar {
    let a = pr_t_inf.sqrt();
    let x = c * pe_t;

    // The Pe_t -> 0 branch. Written as a NOT of the positive test so a NaN
    // `pe_t` takes it too rather than propagating.
    if !(2.0 * x * a > Scalar::EPSILON) {
        return 2.0 * pr_t_inf;
    }

    let u = 1.0 / (x * a);
    let h = if u < 1e-2 {
        // h(u) = sum_{k>=0} (-u)^k/(k+2)! - the series S37.2 derives.
        // Truncated after u^4/720, whose first dropped term is u^5/5040
        // < 4e-14 of h at the switch-over point.
        0.5 - u / 6.0 + u * u / 24.0 - u * u * u / 120.0 + u * u * u * u / 720.0
    } else {
        ((-u).exp() + u - 1.0) / (u * u)
    };

    pr_t_inf / (0.5 + h)
}

// ==========================================================================
//  §25.2  Gas properties and the ideal-gas state
// ==========================================================================

/// The fixed gas properties SPEC-LIT S25 states for v1: constant molar mass
/// (air), constant `cp`, constant molecular conductivity. A temperature- or
/// composition-dependent `cp(T)` is, per SPEC-LIT S26, "a coefficient
/// change, not a structure change" - it would replace [`Self::cp`] with a
/// function without touching how [`Energy`] assembles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GasProperties {
    /// Universal gas constant, J/(mol K).
    pub r_universal: Scalar,
    /// Molar mass, kg/mol. `0.0289647` is dry air (CODATA/ICAO standard
    /// atmosphere).
    pub w: Scalar,
    /// Specific heat at constant pressure, J/(kg K).
    pub cp: Scalar,
    /// `cp/cv`, used only in the S25.1/S25.2 divergence constraint and `p0`
    /// ODE.
    pub gamma: Scalar,
    /// Molecular thermal conductivity, W/(m K).
    pub k: Scalar,
    /// Turbulent Prandtl number - S26's `k_eff = k + rho cp nu_t/Pr_t`.
    pub pr_t: Scalar,
    /// Molecular Prandtl number, `nu cp rho / k` - SPEC-LIT S29.3's
    /// Jayatilleke thermal wall function needs it apart from `Pr_t`; nothing
    /// else in this module does, because `k_eff`'s molecular half is already
    /// `k` directly. 0.71 is air at ambient conditions, the same default
    /// [`crate::scalar_transport::ScalarTransportCoeffs::pr`] carries.
    pub pr: Scalar,
    /// Which closure supplies `Pr_t` - SPEC-LIT S37. [`PrtModel::Constant`]
    /// (this struct's own [`Self::pr_t`] everywhere) unless a case names
    /// otherwise; [`PrtModel::KaysCrawford`] reads [`Self::pr_t`] as
    /// `Pr_t_inf`, the free-stream asymptote, and varies `Pr_t` between that
    /// and `2 Pr_t_inf` with the local turbulent Peclet number.
    pub pr_t_model: PrtModel,
}

impl Default for GasProperties {
    /// Air at approximately 300 K: `R_s = R/W approx 287.05 J/(kg K)`,
    /// `cp = 1006 J/(kg K)`, `gamma = 1.4`, `k = 0.026 W/(m K)`
    /// (Incropera, table A.4), `Pr_t = 0.85` (Kays 1994 - the same value
    /// [`crate::scalar_transport::ScalarTransportCoeffs`] defaults to, which
    /// is what makes the two comparable in the Boussinesq-consistency test).
    fn default() -> Self {
        Self {
            r_universal: 8.314_462_618,
            w: 0.0289647,
            cp: 1006.0,
            gamma: 1.4,
            k: 0.026,
            pr_t: 0.85,
            pr: 0.71,
            pr_t_model: PrtModel::Constant,
        }
    }
}

impl GasProperties {
    /// `R_s = R/W`, the specific gas constant SPEC-LIT S25 puts in
    /// `rho = p0/(R_s T)`.
    pub fn r_s(&self) -> Scalar {
        self.r_universal / self.w
    }

    pub fn validate(&self) -> Result<()> {
        let positive = [
            ("gasProperties/R", self.r_universal),
            ("gasProperties/W", self.w),
            ("gasProperties/Cp", self.cp),
            ("gasProperties/k", self.k),
            ("gasProperties/Prt", self.pr_t),
            ("gasProperties/Pr", self.pr),
        ];
        for (name, v) in positive {
            if !(v > 0.0) || !v.is_finite() {
                return Err(Error::Config(format!(
                    "{name} is {v}; it has to be finite and positive"
                )));
            }
        }
        if !(self.gamma > 1.0) || !self.gamma.is_finite() {
            return Err(Error::Config(format!(
                "gasProperties/gamma is {}; cp/cv > 1 for any real gas, and \
                 the S25.2 p0 ODE divides by it",
                self.gamma
            )));
        }
        Ok(())
    }

    /// Read `R`, `W` (or `M`), `Cp`, `gamma` and `k` from
    /// `constant/thermophysicalProperties` where present, leaving
    /// [`Default::default`]'s air values in place for anything the file does
    /// not name. A missing file is not an error - same convention as
    /// [`crate::momentum::BuoyancyCoeffs::from_case`].
    pub fn from_case(case_dir: &Path) -> Result<Self> {
        let mut c = Self::default();
        let p = case_dir.join("constant").join("thermophysicalProperties");
        if !p.exists() {
            return Ok(c);
        }
        let d = FoamDict::read(&p)?;
        c.r_universal = d.scalar("R", c.r_universal);
        c.w = d.scalar("W", d.scalar("M", c.w));
        c.cp = d.scalar("Cp", c.cp);
        c.gamma = d.scalar("gamma", c.gamma);
        c.k = d.scalar("k", c.k);
        c.pr_t = d.scalar("Prt", c.pr_t);
        c.pr = d.scalar("Pr", c.pr);
        // SPEC-LIT S37.4, the OpenFOAM route's own spelling. Absent keeps
        // `constant`, which is what every case written before S37 existed
        // means; a spelling this solver does not know is a S13.4 error
        // naming both, not a silent fall-back to the default.
        if let Some(w) = d.get("PrtModel") {
            c.pr_t_model = PrtModel::parse("thermophysicalProperties/PrtModel", w)?;
        }
        Ok(c)
    }
}

/// Whether the pressure `p0(t)` is free to rise (a closed compartment) or
/// pinned to the ambient value (anything with an opening to atmosphere) -
/// SPEC-LIT S25.2's two cases, stated verbatim: "sealed: Phi_b = 0" and
/// "open domain: p0 = const, dp0/dt = 0". A sealed domain that genuinely
/// vents (`Phi_b != 0`) is out of v1's scope; see [`GasState::advance_p0`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DomainKind {
    Sealed,
    Open,
}

/// `g_ref = q_w / k_eff` - SPEC-LIT S26's translation from an imposed wall
/// heat flux to the S4 Robin triple's `ref_grad`, for a case or test setting
/// up a fixed-flux boundary on `T`. `k_eff` should be the value AT THAT FACE;
/// with a turbulent `nu_t` at the wall this is exact only at the iteration it
/// is evaluated at, same as any other lagged effective diffusivity in this
/// crate.
pub fn flux_to_grad(q_w: Scalar, k_eff: Scalar) -> Scalar {
    q_w / k_eff
}

// ==========================================================================
//  Kernels - cuda/energy.cu
// ==========================================================================

struct EnergyKernels {
    accumulate: CudaFunction,
    k_eff: CudaFunction,
    /// SPEC-LIT S37.3 - the `k_eff` pass with a LOCAL `Pr_t`. Loaded
    /// unconditionally beside [`Self::k_eff`] (one `cuModuleGetFunction`
    /// against a module already resident) rather than lazily behind the
    /// model selection, so a case that switches models mid-life cannot
    /// discover a missing symbol at the first `correct()`.
    k_eff_kays_crawford: CudaFunction,
    target_divergence: CudaFunction,
    fixed_flux: CudaFunction,
    cp_refused: CudaFunction,
    /// SPEC-LIT 120.8 - the thermal wall family's triple rewrite.
    thermal_wall: CudaFunction,
}

impl EnergyKernels {
    fn new(gpu: &Gpu) -> Result<Self> {
        let k = KernelSet::new(gpu, crate::kernels::ENERGY)?;
        Ok(Self {
            accumulate: k.func("energyAccumulate")?,
            k_eff: k.func("energyKEff")?,
            k_eff_kays_crawford: k.func("energyKEffKaysCrawford")?,
            target_divergence: k.func("energyTargetDivergence")?,
            fixed_flux: k.func("energyFixedFluxTemperature")?,
            cp_refused: k.func("energyCpRefused")?,
            thermal_wall: k.func("energyThermalWall")?,
        })
    }

    fn accumulate(&self, gpu: &Gpu, dst: &mut DevBuf<Scalar>, src: &DevBuf<Scalar>, n: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        if dst.len() < n || src.len() < n {
            return Err(Error::Config(format!(
                "energy: accumulate wants {n} elements, dst has {} and src has {}",
                dst.len(),
                src.len()
            )));
        }
        let nl = n as Label;
        unsafe {
            gpu.stream()
                .launch_builder(&self.accumulate)
                .arg(&mut *dst)
                .arg(src)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn k_eff(
        &self,
        gpu: &Gpu,
        dst: &mut DevBuf<Scalar>,
        rho_f: &DevBuf<Scalar>,
        nut_f: &DevBuf<Scalar>,
        k_mol: Scalar,
        cp_over_prt: Scalar,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let nl = n as Label;
        unsafe {
            gpu.stream()
                .launch_builder(&self.k_eff)
                .arg(&mut *dst)
                .arg(rho_f)
                .arg(nut_f)
                .arg(&k_mol)
                .arg(&cp_over_prt)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }

    /// SPEC-LIT S37.3's `k_eff` pass: the same face loop as [`Self::k_eff`],
    /// with `Pr_t` evaluated per face from the local turbulent Peclet number
    /// instead of divided into `cp` once on the host.
    #[allow(clippy::too_many_arguments)]
    fn k_eff_kays_crawford(
        &self,
        gpu: &Gpu,
        dst: &mut DevBuf<Scalar>,
        rho_f: &DevBuf<Scalar>,
        nut_f: &DevBuf<Scalar>,
        k_mol: Scalar,
        cp: Scalar,
        nu: Scalar,
        pr: Scalar,
        pr_t_inf: Scalar,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let nl = n as Label;
        let c = KAYS_CRAWFORD_C;
        let eps = Scalar::EPSILON;
        unsafe {
            gpu.stream()
                .launch_builder(&self.k_eff_kays_crawford)
                .arg(&mut *dst)
                .arg(rho_f)
                .arg(nut_f)
                .arg(&k_mol)
                .arg(&cp)
                .arg(&nu)
                .arg(&pr)
                .arg(&pr_t_inf)
                .arg(&c)
                .arg(&eps)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn target_divergence(
        &self,
        gpu: &Gpu,
        dst: &mut DevBuf<Scalar>,
        q: &DevBuf<Scalar>,
        q_cond: &DevBuf<Scalar>,
        rho: &DevBuf<Scalar>,
        t: &DevBuf<Scalar>,
        cp: Scalar,
        inv_gamma_p0: Scalar,
        dp0dt: Scalar,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let nl = n as Label;
        unsafe {
            gpu.stream()
                .launch_builder(&self.target_divergence)
                .arg(&mut *dst)
                .arg(q)
                .arg(q_cond)
                .arg(rho)
                .arg(t)
                .arg(&cp)
                .arg(&inv_gamma_p0)
                .arg(&dp0dt)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }

    /// SPEC-LIT §32.2's fixed-flux rewrite, on the `n` faces `face` names.
    fn fixed_flux(
        &self,
        gpu: &Gpu,
        fr: &mut DevBuf<Scalar>,
        ref_grad: &mut DevBuf<Scalar>,
        ref_value: &DevBuf<Scalar>,
        k_eff_wall: &DevBuf<Scalar>,
        face: &DevBuf<Label>,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let nl = n as Label;
        unsafe {
            gpu.stream()
                .launch_builder(&self.fixed_flux)
                .arg(fr)
                .arg(ref_grad)
                .arg(ref_value)
                .arg(k_eff_wall)
                .arg(face)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }

    /// SPEC-LIT 120.8's thermal-wall rewrite, on the `n` listed faces. The
    /// five parameter arrays and `sigma` are f64 in both builds - the host
    /// uploaded them widened once - and the kernel is
    /// [`ThermalFace::triple`](crate::cht::ambient::ThermalFace::triple)'s
    /// device twin, in the same operation order.
    #[allow(clippy::too_many_arguments)]
    fn thermal_wall(
        &self,
        gpu: &Gpu,
        fr: &mut DevBuf<Scalar>,
        ref_value: &mut DevBuf<Scalar>,
        ref_grad: &mut DevBuf<Scalar>,
        tb: &DevBuf<Scalar>,
        psi: &DevBuf<Scalar>,
        b_face_cells: &DevBuf<Label>,
        k_eff_wall: &DevBuf<Scalar>,
        b_delta_coeffs: &DevBuf<Scalar>,
        phi_conv_b: &DevBuf<Scalar>,
        b_mag_sf: &DevBuf<Scalar>,
        face: &DevBuf<Label>,
        h: &DevBuf<f64>,
        t_inf: &DevBuf<f64>,
        eps: &DevBuf<f64>,
        r_layers: &DevBuf<f64>,
        q_in: &DevBuf<f64>,
        advective: &DevBuf<Label>,
        sigma: f64,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let nl = n as Label;
        unsafe {
            gpu.stream()
                .launch_builder(&self.thermal_wall)
                .arg(fr)
                .arg(ref_value)
                .arg(ref_grad)
                .arg(tb)
                .arg(psi)
                .arg(b_face_cells)
                .arg(k_eff_wall)
                .arg(b_delta_coeffs)
                .arg(phi_conv_b)
                .arg(b_mag_sf)
                .arg(face)
                .arg(h)
                .arg(t_inf)
                .arg(eps)
                .arg(r_layers)
                .arg(q_in)
                .arg(advective)
                .arg(&sigma)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }
}

// ==========================================================================
//  §25  Gas state - rho(p0, T) and the p0(t) ODE
// ==========================================================================

/// The members of a reacting gas and their molar masses - SPEC-LIT 133.10.
///
/// The solved members `k` in the order their mass-fraction fields are handed
/// to [`GasState::update_density_mixture`], and the inert remainder `N` that
/// closes them (§19, `Y_N = 1 - Σ_k Y_k`). (133.19):
///
/// ```text
/// 1/W = 1/W_N + Σ_k Y_k (1/W_k - 1/W_N)
/// ```
///
/// which is (133.3)'s `Σ_m Y_m/W_m` with the inert's fraction written out,
/// and equals it while `Σ_k Y_k <= 1` (where §19's clip of `Y_N` at zero is
/// idle; [`crate::species::Species::max_sum_error`] measures when it is not).
#[derive(Debug, Clone, PartialEq)]
pub struct GasMixture {
    names: Vec<String>,
    w: Vec<f64>,
    inert: String,
    w_inert: f64,
}

impl GasMixture {
    /// `solved` as `(name, W)` and the inert `(name, W)`, `W` in kg/mol.
    /// A molar mass that is not finite and positive is refused, naming the
    /// member.
    pub fn new(solved: &[(&str, f64)], inert: (&str, f64)) -> Result<Self> {
        for (name, w) in solved.iter().chain(std::iter::once(&inert)) {
            if !(*w > 0.0) || !w.is_finite() {
                return Err(Error::Config(format!(
                    "gas mixture: the molar mass of \"{name}\" is {w} kg/mol; (133.3) \
                     needs a finite positive W for every member (SPEC-LIT 133.10)"
                )));
            }
        }
        Ok(Self {
            names: solved.iter().map(|(n, _)| (*n).to_string()).collect(),
            w: solved.iter().map(|(_, w)| *w).collect(),
            inert: inert.0.to_string(),
            w_inert: inert.1,
        })
    }

    /// The solved members' names, in field order.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    pub fn inert_name(&self) -> &str {
        &self.inert
    }

    pub fn n_solved(&self) -> usize {
        self.names.len()
    }

    /// `1/W_k - 1/W_N`, mol/kg: member `k`'s coefficient in (133.19) and
    /// in (133.21)'s molar sum.
    pub fn coefficient(&self, k: usize) -> f64 {
        1.0 / self.w[k] - 1.0 / self.w_inert
    }

    /// (133.19) on the host from the solved fractions `y`, mol/kg - the
    /// formula [`GasState::update_density_mixture`] evaluates on the device,
    /// in the same order.
    pub fn inverse_molar_mass(&self, y: &[f64]) -> f64 {
        let mut acc = 1.0 / self.w_inert;
        for (k, yk) in y.iter().enumerate().take(self.n_solved()) {
            acc += self.coefficient(k) * yk;
        }
        acc
    }
}

/// The two domain integrals of SPEC-LIT (133.22)'s sealed `p0` ODE, f64 in
/// both builds: [`Energy::constraint_integrals`] forms them from the last
/// [`Energy::update_target_divergence`] on a [`GasState`] with a mixture,
/// and [`GasState::advance_p0_mixture`] takes them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstraintIntegrals {
    /// `∫ D dV`, m3/s: (133.21)'s dilatation without its `dp0/dt` term.
    pub dilatation: f64,
    /// `∫ (1/γ) dV`, m3, with `1/γ_c = 1 - R_s,c/cp_c`.
    pub inv_gamma_volume: f64,
}

/// `cuda/energy.cu`'s (133.19)-(133.20) kernels.
struct MixKernels {
    fill: CudaFunction,
    axpy: CudaFunction,
    density: CudaFunction,
    round: CudaFunction,
}

impl MixKernels {
    /// `acc[..len] = v`.
    fn fill(&self, gpu: &Gpu, acc: &mut DevBuf<Acc>, v: Acc, len: usize) -> Result<()> {
        let nl = len as Label;
        unsafe {
            gpu.stream().launch_builder(&self.fill).arg(acc).arg(&v).arg(&nl).launch(cfg_for(len))?;
        }
        Ok(())
    }

    /// `acc[..len] += a x`.
    fn axpy(&self, gpu: &Gpu, acc: &mut DevBuf<Acc>, x: &DevBuf<Scalar>, a: Acc, len: usize) -> Result<()> {
        let nl = len as Label;
        unsafe {
            gpu.stream()
                .launch_builder(&self.axpy)
                .arg(acc)
                .arg(x)
                .arg(&a)
                .arg(&nl)
                .launch(cfg_for(len))?;
        }
        Ok(())
    }

    /// (133.19) into `acc[..len]`: `1/W_N`, then each member `k`'s
    /// `(1/W_k - 1/W_N) Y_k` from `y(k)`, in member order.
    fn inv_w<'a>(
        &self,
        gpu: &Gpu,
        table: &GasMixture,
        acc: &mut DevBuf<Acc>,
        y: impl Fn(usize) -> &'a DevBuf<Scalar>,
        len: usize,
    ) -> Result<()> {
        self.fill(gpu, acc, 1.0 / table.w_inert, len)?;
        for k in 0..table.n_solved() {
            self.axpy(gpu, acc, y(k), table.coefficient(k), len)?;
        }
        Ok(())
    }

    /// (133.20): `rho[..len] = (p0/R)/(T (1/W))`.
    fn density(
        &self,
        gpu: &Gpu,
        rho: &mut DevBuf<Scalar>,
        t: &DevBuf<Scalar>,
        inv_w: &DevBuf<Acc>,
        p0_over_r: Acc,
        len: usize,
    ) -> Result<()> {
        let nl = len as Label;
        unsafe {
            gpu.stream()
                .launch_builder(&self.density)
                .arg(rho)
                .arg(t)
                .arg(inv_w)
                .arg(&p0_over_r)
                .arg(&nl)
                .launch(cfg_for(len))?;
        }
        Ok(())
    }

    /// `out[..len] = acc`, rounded once.
    fn round(&self, gpu: &Gpu, out: &mut DevBuf<Scalar>, acc: &DevBuf<Acc>, len: usize) -> Result<()> {
        let nl = len as Label;
        unsafe {
            gpu.stream().launch_builder(&self.round).arg(out).arg(acc).arg(&nl).launch(cfg_for(len))?;
        }
        Ok(())
    }
}

/// A [`GasState`]'s mixture: the table, its kernels and the buffers
/// (133.19)-(133.21) are formed in.
struct MixState {
    table: GasMixture,
    k: MixKernels,
    /// `[n_cells]` (133.19) at the current level, in `Acc`.
    inv_w: DevBuf<Acc>,
    /// `[n_cells]` the same, rounded to the build's scalar - what
    /// [`Energy`]'s `rho* cp` under backward divides by.
    inv_w_s: DevBuf<Scalar>,
    /// `[max(n_cells, n_boundary_faces)]` (133.19) of the other three
    /// levels, one at a time.
    scratch: DevBuf<Acc>,
    /// `[n_cells]` `Σ_k (1/W_k - 1/W_N) S_k`, mol/(m3 s), as last set.
    mol: DevBuf<Acc>,
    /// Whether [`GasState::update_density_mixture`] has run since
    /// [`GasState::use_mixture`].
    formed: bool,
}

/// `rho = p0/(R_s T)` on the device, and the thermodynamic pressure `p0(t)`
/// on the host - SPEC-LIT S25. `rho` carries its own old time levels so that
/// [`Energy`]'s `rho*cp`-weighted `ddt` (S26) has `rho^{n-1}`, `rho^{n-2}`
/// available whichever time scheme is running, the same way every other
/// field in this crate does (S13.3).
pub struct GasState<'m> {
    m: &'m GpuMesh,
    props: GasProperties,
    domain: DomainKind,

    p0: Scalar,
    /// `p0^{n-1}`, `p0^{n-2}` - rotated by [`Self::advance_time_levels`],
    /// once per time step, in step with every field's `f00 <- f0 <- f`.
    p0_0: Scalar,
    p0_00: Scalar,
    dp0dt: Scalar,

    rho: GpuScalarField,
    fldk: FieldKernels,
    /// SPEC-LIT 133.10: `None` is §25's one gas of constant `W`, and every
    /// launch it ran before CHR-11.
    mix: Option<MixState>,
    /// SPEC-LIT 93.5: made by the first [`Self::scan`].
    scan: Option<ScanKernels>,
}

/// Doubles of one block's part; `LmScan` of `cuda/energy.cu`.
const SCAN_WORDS: usize = 7;

struct ScanKernels {
    part: CudaFunction,
    fold: CudaFunction,
    not_finite: CudaFunction,
    terms: CudaFunction,
    mean: CudaFunction,
    parts: DevBuf<f64>,
    out: DevBuf<f64>,
    /// Made by the first [`GasState::mean_mach`].
    m_v: Option<DevBuf<Scalar>>,
    mean_out: DevBuf<f64>,
}

/// What a low-Mach run says of the fields a step left ([`GasState::scan`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepScan {
    /// The largest cell Mach number, and the first cell that has it.
    pub mach_max: Scalar,
    pub cell_of_max: usize,
    /// The least and the largest `T` and `rho`.
    pub t: [Scalar; 2],
    pub rho: [Scalar; 2],
    /// Every value of `T`, `rho`, `U`, `p` and the other fields is finite.
    pub finite: bool,
}

impl StepScan {
    pub(crate) fn of(v: &[f64]) -> Self {
        Self {
            mach_max: v[0] as Scalar,
            cell_of_max: v[5] as usize,
            t: [v[1] as Scalar, v[3] as Scalar],
            rho: [v[2] as Scalar, v[4] as Scalar],
            finite: v[6] == 0.0,
        }
    }
}

impl<'m> GasState<'m> {
    pub fn new(
        gpu: &Gpu,
        m: &'m GpuMesh,
        props: GasProperties,
        domain: DomainKind,
        p0_init: Scalar,
    ) -> Result<Self> {
        props.validate()?;
        if !(p0_init > 0.0) || !p0_init.is_finite() {
            return Err(Error::Config(format!(
                "p0 initial value is {p0_init}; the ideal gas law needs a \
                 positive absolute pressure"
            )));
        }

        Ok(Self {
            m,
            props,
            domain,
            p0: p0_init,
            p0_0: p0_init,
            p0_00: p0_init,
            dp0dt: 0.0,
            rho: GpuScalarField::zeros(gpu, m, "rho")?,
            fldk: FieldKernels::new(gpu)?,
            mix: None,
            scan: None,
        })
    }

    pub fn props(&self) -> &GasProperties {
        &self.props
    }

    pub fn domain(&self) -> DomainKind {
        self.domain
    }

    pub fn p0(&self) -> Scalar {
        self.p0
    }

    pub fn dp0dt(&self) -> Scalar {
        self.dp0dt
    }

    /// Restore `dp0dt` directly - SPEC-LIT §31.2's restart requirement of
    /// substance for `ofgpu-lowmach`: [`Energy::update_target_divergence`]
    /// reads `dp0dt` at a ONE-ITERATION LAG (the value [`Self::advance_p0`]
    /// left behind at the end of the previous unit of work), exactly the
    /// segregated lag every other coupling coefficient in that driver
    /// already runs at. A `GasState` rebuilt fresh from a checkpoint's `p0`
    /// alone starts with `dp0dt = 0`, which is correct on a cold start and
    /// wrong on a restart of a sealed (§25.2) case with an ongoing heat
    /// release - the FIRST pressure solve after resuming would then
    /// assemble the low-Mach target divergence missing the
    /// `-dp0dt/(gamma p0)` term the continuous run's own next step carried.
    /// Does not touch `p0` itself or either old time level.
    pub fn set_dp0dt(&mut self, v: Scalar) {
        self.dp0dt = v;
    }

    pub fn rho(&self) -> &GpuScalarField {
        &self.rho
    }

    /// `rho(T)` at the CURRENT `p0`, on the host - exactly the formula
    /// [`Self::update_density`] evaluates on the device, exposed so a test or
    /// a diagnostic can compute it without a round trip. This is what
    /// `tests::buoyancy_matches_the_density_ratio_at_any_deltat` checks
    /// against [`crate::momentum::BuoyancyCoeffs`].
    pub fn rho_at(&self, t: Scalar) -> Scalar {
        self.p0 / (self.props.r_s() * t)
    }

    /// Put back `rho`'s two old levels from host copies taken earlier - the
    /// one use is `ofgpu-lowmach`'s end-of-run density refresh (D17-U10),
    /// which saves them before an `update_density` and restores them after
    /// it, so the refresh writes the current level only. A slice whose length
    /// is not the level's is refused by name and nothing is written.
    pub fn restore_rho_old_levels(&mut self, gpu: &Gpu, f0: &[Scalar], f00: &[Scalar]) -> Result<()> {
        let (n0, n00) = (self.rho.f0.len(), self.rho.f00.len());
        if f0.len() != n0 || f00.len() != n00 {
            return Err(Error::Config(format!(
                "GasState::restore_rho_old_levels: {} and {} values for rho's old levels \
                 of {n0} and {n00} cells",
                f0.len(),
                f00.len()
            )));
        }
        gpu.write(&mut self.rho.f0, f0)?;
        gpu.write(&mut self.rho.f00, f00)
    }

    /// Refresh `rho` (and its two old time levels) from `T` (and ITS two old
    /// time levels) at the `p0` each level held - SPEC-LIT S25: "rho lives on
    /// the device; update each outer iteration."
    ///
    /// Uses only [`field_ops::set_field`] and [`field_ops::divide_field`],
    /// which is why there is no `energyGasDensity` kernel in `cuda/energy.cu`
    /// - two existing, already-tested launches per level cost less than a new
    /// one to save them.
    pub fn update_density(&mut self, gpu: &Gpu, t: &GpuScalarField) -> Result<()> {
        if self.mix.is_some() {
            return Err(Error::Config(
                "GasState::update_density on a gas with a mixture: its rho is \
                 p0 W_mix(Y)/(R T), so call GasState::update_density_mixture with \
                 the members' mass fractions (SPEC-LIT 133.10)"
                    .to_string(),
            ));
        }
        let n = self.m.n_cells;
        let nbf = self.m.n_boundary_faces;
        let rs = self.props.r_s();

        // SPEC-LIT 139.10 (PAR-14): the cell values over the ghost cells too,
        // from `T`'s exchanged halo - a part's processor faces interpolate
        // rho from both sides (`interpolate_linear`'s processor-face pass).
        // A whole mesh has no ghosts: `n_local` is `n`, the same launch.
        let nl = self.m.n_local();
        field_ops::set_field(gpu, &self.fldk, &mut self.rho.f, number(Slot::P0PerRs, 0, self.p0 / rs), nl)?;
        field_ops::divide_field(gpu, &self.fldk, &mut self.rho.f, &t.f, nl)?;

        field_ops::set_field(gpu, &self.fldk, &mut self.rho.bf, number(Slot::P0PerRs, 0, self.p0 / rs), nbf)?;
        field_ops::divide_field(gpu, &self.fldk, &mut self.rho.bf, &t.bf, nbf)?;

        field_ops::set_field(gpu, &self.fldk, &mut self.rho.f0, number(Slot::P0PerRs, 1, self.p0_0 / rs), n)?;
        field_ops::divide_field(gpu, &self.fldk, &mut self.rho.f0, &t.f0, n)?;

        field_ops::set_field(gpu, &self.fldk, &mut self.rho.f00, number(Slot::P0PerRs, 2, self.p0_00 / rs), n)?;
        field_ops::divide_field(gpu, &self.fldk, &mut self.rho.f00, &t.f00, n)?;

        Ok(())
    }

    /// SPEC-LIT S25.2: advance `p0` by one explicit-Euler step of
    ///
    /// ```text
    /// dp0/dt = (gamma/V_dom) * ((gamma-1)/gamma * integral(Q) dV)     sealed
    /// dp0/dt = 0                                                       open
    /// ```
    ///
    /// `total_q` is `integral(Q) dV` over the whole domain, in watts -
    /// [`EnergySources::total_q`] computes exactly that from whatever
    /// the sources and radiation registered this iteration (see the module
    /// doc's second *DESIGN* note for what `Q` does and does not include
    /// here). `Phi_b` is taken to be exactly zero for `Sealed`, per
    /// SPEC-LIT S25.2's own parenthetical - a vented sealed compartment is
    /// out of v1's scope.
    ///
    /// Returns the new `p0`. A non-positive result is refused rather than
    /// returned: it means the ODE has been driven somewhere the ideal gas
    /// law no longer makes sense, almost always a `dt` far larger than the
    /// heat input can be integrated explicitly at.
    pub fn advance_p0(&mut self, total_q: Scalar, dt: Scalar) -> Result<Scalar> {
        if self.mix.is_some() {
            return Err(Error::Config(
                "GasState::advance_p0 on a gas with a mixture: (25.2)'s (gamma-1)/V \
                 integral(Q) holds for one constant W only, so advance p0 with \
                 GasState::advance_p0_mixture and Energy::constraint_integrals \
                 (SPEC-LIT 133.10)"
                    .to_string(),
            ));
        }
        if !(dt >= 0.0) || !dt.is_finite() {
            return Err(Error::Config(format!(
                "GasState::advance_p0: dt is {dt}"
            )));
        }
        if !total_q.is_finite() {
            return Err(Error::Config(format!(
                "GasState::advance_p0: total_q (integral of Q over the \
                 domain) is {total_q}"
            )));
        }

        match self.domain {
            DomainKind::Open => {
                self.dp0dt = 0.0;
            }
            DomainKind::Sealed => {
                let gamma = self.props.gamma;
                let v_dom = self.m.total_volume;
                if !(v_dom > 0.0) {
                    return Err(Error::Config(
                        "GasState::advance_p0: the mesh's total volume is \
                         zero or negative"
                            .to_string(),
                    ));
                }
                self.dp0dt = (gamma / v_dom) * ((gamma - 1.0) / gamma * total_q);
                self.p0 += self.dp0dt * dt;
                if !(self.p0 > 0.0) || !self.p0.is_finite() {
                    return Err(Error::Config(format!(
                        "GasState::advance_p0: p0 advanced to {}, which is \
                         not a usable absolute pressure - dt is probably too \
                         large for an explicit step of this heat input",
                        self.p0
                    )));
                }
            }
        }
        Ok(self.p0)
    }

    /// Give this gas a mixture - SPEC-LIT 133.10. From here on its `rho` is
    /// (133.20), formed by [`Self::update_density_mixture`] (and
    /// [`Self::update_density`] is refused), its sealed `p0` advances by
    /// (133.22) through [`Self::advance_p0_mixture`] (and [`Self::advance_p0`]
    /// is refused), and [`Energy::update_target_divergence`] forms (133.21).
    /// The molar-change sum starts at zero.
    pub fn use_mixture(&mut self, gpu: &Gpu, table: GasMixture) -> Result<()> {
        let k = KernelSet::new(gpu, crate::kernels::ENERGY)?;
        // SPEC-LIT 139.1: the cell buffers carry the halo (`n_local`); the
        // scratch is at least n_local AND face-sized, whichever is bigger.
        let n_local = self.m.n_local().max(1);
        let n_any = n_local.max(self.m.n_boundary_faces).max(1);
        self.mix = Some(MixState {
            table,
            k: MixKernels {
                fill: k.func("energyFillAcc")?,
                axpy: k.func("energyAxpyAcc")?,
                density: k.func("energyMixtureDensity")?,
                round: k.func("energyRoundAcc")?,
            },
            inv_w: gpu.zeros(n_local)?,
            inv_w_s: gpu.zeros(n_local)?,
            scratch: gpu.zeros(n_any)?,
            mol: gpu.zeros(n_local)?,
            formed: false,
        });
        Ok(())
    }

    /// The mixture [`Self::use_mixture`] gave, if any.
    pub fn mixture(&self) -> Option<&GasMixture> {
        self.mix.as_ref().map(|x| &x.table)
    }

    /// `(1/W, Σ_k (1/W_k - 1/W_N) S_k)` per cell in `Acc`, for
    /// [`Energy::update_target_divergence`]'s (133.21); `None` without a
    /// mixture. Refused before the first [`Self::update_density_mixture`].
    fn mixture_cells(&self) -> Result<Option<(&DevBuf<Acc>, &DevBuf<Acc>)>> {
        match &self.mix {
            None => Ok(None),
            Some(x) if !x.formed => Err(Error::Config(
                "the gas mixture's 1/W has not been formed: call \
                 GasState::update_density_mixture before the target divergence \
                 (SPEC-LIT 133.10)"
                    .to_string(),
            )),
            Some(x) => Ok(Some((&x.inv_w, &x.mol))),
        }
    }

    /// The current level's (133.19), rounded, when this gas has a formed
    /// mixture: what `rho* cp` under backward divides by.
    fn mixture_inv_w_scalar(&self) -> Option<&DevBuf<Scalar>> {
        self.mix.as_ref().filter(|x| x.formed).map(|x| &x.inv_w_s)
    }

    /// (133.19)-(133.20): `1/W` from the solved members' mass fractions `ys`
    /// (in [`GasMixture::names`] order) and `rho = p0/(R T (1/W))`, on every
    /// cell and boundary face at the current level and on the cells at the
    /// two old levels, each level from its own `T`, `Y` and `p0` - the levels
    /// [`Self::update_density`] refreshes, with the members' own old levels
    /// in place of a constant `W`. Every sum and quotient is formed in `Acc`
    /// and rounded once. Refused by name: no mixture, a field count other
    /// than the table's, a field shorter than the mesh.
    pub fn update_density_mixture(
        &mut self,
        gpu: &Gpu,
        t: &GpuScalarField,
        ys: &[&GpuScalarField],
    ) -> Result<()> {
        let (n, nbf) = (self.m.n_cells, self.m.n_boundary_faces);
        let r = Acc::from(self.props.r_universal);
        let [p0_r, p0_0_r, p0_00_r] =
            [(0, self.p0), (1, self.p0_0), (2, self.p0_00)].map(|(k, p)| number64(Slot::P0PerR, k, Acc::from(p) / r));
        let GasState { mix, rho, .. } = self;
        let Some(x) = mix.as_mut() else {
            return Err(Error::Config(
                "GasState::update_density_mixture on a gas without a mixture: call \
                 GasState::use_mixture first (SPEC-LIT 133.10)"
                    .to_string(),
            ));
        };
        if ys.len() != x.table.n_solved() {
            return Err(Error::Config(format!(
                "GasState::update_density_mixture: {} mass-fraction fields for the {} \
                 solved members {:?} of the mixture (SPEC-LIT 133.10)",
                ys.len(),
                x.table.n_solved(),
                x.table.names
            )));
        }
        for (y, name) in ys.iter().zip(&x.table.names) {
            if y.f.len() < n || y.f0.len() < n || y.f00.len() < n || y.bf.len() < nbf {
                return Err(Error::Config(format!(
                    "GasState::update_density_mixture: the field of \"{name}\" is not on \
                     this mesh ({n} cells, {nbf} boundary faces) (SPEC-LIT 133.10)"
                )));
            }
        }
        let MixState { table, k, inv_w, inv_w_s, scratch, formed, .. } = x;
        if n > 0 {
            k.inv_w(gpu, table, inv_w, |m| &ys[m].f, n)?;
            k.density(gpu, &mut rho.f, &t.f, inv_w, p0_r, n)?;
            k.round(gpu, inv_w_s, inv_w, n)?;
            k.inv_w(gpu, table, scratch, |m| &ys[m].f0, n)?;
            k.density(gpu, &mut rho.f0, &t.f0, scratch, p0_0_r, n)?;
            k.inv_w(gpu, table, scratch, |m| &ys[m].f00, n)?;
            k.density(gpu, &mut rho.f00, &t.f00, scratch, p0_00_r, n)?;
        }
        if nbf > 0 {
            k.inv_w(gpu, table, scratch, |m| &ys[m].bf, nbf)?;
            k.density(gpu, &mut rho.bf, &t.bf, scratch, p0_r, nbf)?;
        }
        *formed = true;
        Ok(())
    }

    /// (133.21)'s molar sum `Σ_k (1/W_k - 1/W_N) S_k` per cell, mol/(m3 s),
    /// from each solved member's net mass source `S_k = W_k omega_k - div
    /// Γ_k` in kg/(m3 s), in [`GasMixture::names`] order; the inert's
    /// `S_N = -Σ_k S_k` is the closure the coefficient already holds. Held
    /// until the next call (zero after [`Self::use_mixture`]). A reaction
    /// source of §19's constant-density equation is `(Y* - Y°)/dt` in 1/s and
    /// is multiplied by `rho` before it comes here. Refused by name: no
    /// mixture, a count other than the table's, a buffer shorter than the
    /// mesh.
    pub fn set_molar_change(&mut self, gpu: &Gpu, sources: &[&DevBuf<Scalar>]) -> Result<()> {
        let n = self.m.n_cells;
        let Some(x) = self.mix.as_mut() else {
            return Err(Error::Config(
                "GasState::set_molar_change on a gas without a mixture: call \
                 GasState::use_mixture first (SPEC-LIT 133.10)"
                    .to_string(),
            ));
        };
        if sources.len() != x.table.n_solved() {
            return Err(Error::Config(format!(
                "GasState::set_molar_change: {} sources for the {} solved members {:?} \
                 of the mixture (SPEC-LIT 133.10)",
                sources.len(),
                x.table.n_solved(),
                x.table.names
            )));
        }
        for (src, name) in sources.iter().zip(&x.table.names) {
            if src.len() < n {
                return Err(Error::Config(format!(
                    "GasState::set_molar_change: the source of \"{name}\" has {} cells, the \
                     mesh has {n} (SPEC-LIT 133.10)",
                    src.len()
                )));
            }
        }
        if n == 0 {
            return Ok(());
        }
        let MixState { table, k, mol, .. } = x;
        k.fill(gpu, mol, 0.0, n)?;
        for (m, src) in sources.iter().enumerate() {
            k.axpy(gpu, mol, src, table.coefficient(m), n)?;
        }
        Ok(())
    }

    /// (133.22): one explicit-Euler step of the sealed `p0` ODE
    ///
    /// ```text
    /// dp0/dt = p0 ∫ D dV / ∫ (1/γ) dV      sealed;   dp0/dt = 0   open
    /// ```
    ///
    /// from [`Energy::constraint_integrals`], in f64, `p0` rounded once.
    /// Returns `dp0/dt` in f64; [`Self::dp0dt`] holds it rounded. With one
    /// constant `W` and `γ = cp/(cp - R/W)` it is (25.2)'s `(γ-1)/V ∫Q`.
    /// Refused by name: no mixture, a non-finite integral, a `∫ (1/γ) dV`
    /// that is not positive, and a `p0` that leaves the positive reals.
    pub fn advance_p0_mixture(&mut self, c: ConstraintIntegrals, dt: Scalar) -> Result<f64> {
        if self.mix.is_none() {
            return Err(Error::Config(
                "GasState::advance_p0_mixture on a gas without a mixture: its p0 \
                 advances by GasState::advance_p0 (SPEC-LIT 25.2, 133.10)"
                    .to_string(),
            ));
        }
        if !(dt >= 0.0) || !dt.is_finite() {
            return Err(Error::Config(format!("GasState::advance_p0_mixture: dt is {dt}")));
        }
        if !c.dilatation.is_finite() || !(c.inv_gamma_volume > 0.0) || !c.inv_gamma_volume.is_finite() {
            return Err(Error::Config(format!(
                "GasState::advance_p0_mixture: the constraint integrals are {} m3/s and {} \
                 m3; (133.22) needs finite values and a positive volume integral of 1/gamma \
                 (SPEC-LIT 133.10)",
                c.dilatation, c.inv_gamma_volume
            )));
        }
        match self.domain {
            DomainKind::Open => {
                self.dp0dt = 0.0;
                Ok(0.0)
            }
            DomainKind::Sealed => {
                let p0 = Acc::from(self.p0);
                let rate = p0 * c.dilatation / c.inv_gamma_volume;
                let next = (p0 + rate * Acc::from(dt)) as Scalar;
                if !(next > 0.0) || !next.is_finite() {
                    return Err(Error::Config(format!(
                        "GasState::advance_p0_mixture: p0 advanced to {next}, which is not a \
                         usable absolute pressure - dt is probably too large for an explicit \
                         step (SPEC-LIT 133.10)"
                    )));
                }
                self.p0 = next;
                self.dp0dt = rate as Scalar;
                Ok(rate)
            }
        }
    }

    /// Rotate `p0^{n-2} <- p0^{n-1} <- p0`, in that order - SPEC-LIT S13.3,
    /// applied to the one scalar this module's `ddt` needs it for. Call ONCE
    /// per time step, next to [`field_ops::advance_time_levels`] and
    /// [`crate::timescheme::Ddt::advance`] - the same event, same rule about
    /// not calling it once per outer corrector (SPEC-LIT S13.3).
    pub fn advance_time_levels(&mut self) {
        self.p0_00 = self.p0_0;
        self.p0_0 = self.p0;
    }

    /// Seed both old levels of `p0` at the current value - the scalar
    /// equivalent of [`field_ops::seed_old_time`], for the start of a run.
    pub fn seed_time_levels(&mut self) {
        self.p0_0 = self.p0;
        self.p0_00 = self.p0;
    }

    /// [`mach_number`] on `u.f`, `t.f` and this mesh's cell volumes,
    /// downloaded - SPEC-LIT §93.5. Three host round-trips; a diagnostic,
    /// never in the loop's hot path.
    pub fn mach(
        &self,
        gpu: &Gpu,
        u: &GpuVectorField,
        t: &GpuScalarField,
    ) -> Result<MachReport> {
        let u = gpu.download(&u.f)?;
        let t = gpu.download(&t.f)?;
        let v = gpu.download(&self.m.v)?;
        mach_number(&self.props, &u, &t, &v)
    }

    fn scan_kernels(&mut self, gpu: &Gpu) -> Result<&mut ScanKernels> {
        if self.scan.is_none() {
            let k = KernelSet::new(gpu, crate::kernels::ENERGY)?;
            self.scan = Some(ScanKernels {
                part: k.func("energyStepScan")?,
                fold: k.func("energyStepScanFold")?,
                not_finite: k.func("energyStepNotFinite")?,
                terms: k.func("energyMachTerms")?,
                mean: k.func("energyMeanMach")?,
                parts: gpu.zeros(solver::reduce_partitions(self.m.n_cells) * SCAN_WORDS)?,
                out: gpu.zeros(SCAN_WORDS)?,
                m_v: None,
                mean_out: gpu.zeros(1)?,
            });
        }
        Ok(self.scan.as_mut().expect("made above"))
    }

    fn check_scanned(&self, what: &str, sizes: &[usize]) -> Result<usize> {
        let n = self.m.n_cells;
        if n == 0 || sizes.iter().any(|s| *s < n) {
            return Err(Error::Config(format!("{what}: {n} cells and fields of {sizes:?} values (SPEC-LIT 93.5)")));
        }
        Ok(n)
    }

    /// The largest Mach number of [`mach_number`], the ranges of `t` and of
    /// this gas's `rho`, and whether these two, `u`, `p` and the `others`
    /// are finite everywhere: found on the card and read in one copy of 56
    /// bytes. Each is to the bit what a loop over the fields finds.
    pub fn scan(
        &mut self,
        gpu: &Gpu,
        u: &GpuVectorField,
        t: &GpuScalarField,
        p: &GpuScalarField,
        others: &[&DevBuf<Scalar>],
    ) -> Result<StepScan> {
        let mut sizes = vec![u.f.len(), t.f.len(), p.f.len()];
        sizes.extend(others.iter().map(|x| x.len()));
        let n = self.check_scanned("GasState::scan", &sizes)?;
        let gamma_rs: Scalar = self.props.gamma * self.props.r_s();
        let (cfg, nparts) = solver::reduce_geometry(n);
        let (nl, np) = (n as Label, nparts as Label);
        self.scan_kernels(gpu)?;
        let Self { scan, rho, .. } = self;
        let k = scan.as_mut().expect("made above");
        // SAFETY: every field holds `n` values, `parts` one part a block.
        unsafe {
            gpu.stream()
                .launch_builder(&k.part)
                .arg(&mut k.parts)
                .arg(&u.f)
                .arg(&t.f)
                .arg(&rho.f)
                .arg(&p.f)
                .arg(&gamma_rs)
                .arg(&nl)
                .launch(cfg)?;
            gpu.stream().launch_builder(&k.fold).arg(&mut k.out).arg(&k.parts).arg(&np).launch(solver::one_block())?;
            for x in others {
                gpu.stream().launch_builder(&k.not_finite).arg(&mut k.out).arg(*x).arg(&nl).launch(cfg_for(n))?;
            }
        }
        if step_graph::recording(gpu) {
            step_graph::leave(gpu, Left::Scan, &k.out, SCAN_WORDS)?;
            return Ok(StepScan::of(&[0.0; SCAN_WORDS]));
        }
        Ok(StepScan::of(&gpu.download(&k.out)?))
    }

    /// The numbers of a step that are arguments of its kernels: the pressure
    /// at the levels it will have once the step `opens`, and its rate
    /// (SPEC-LIT 81.17).
    pub(crate) fn numbers_of_step(&self, opens: bool) -> Table {
        let levels = if opens { [self.p0, self.p0, self.p0_0] } else { [self.p0, self.p0_0, self.p0_00] };
        let (rs, r) = (self.props.r_s(), Acc::from(self.props.r_universal));
        let mut t = Table::new();
        for (k, p) in levels.into_iter().enumerate() {
            t.set(Slot::P0PerRs, k, p / rs);
            t.set(Slot::P0PerR, k, (Acc::from(p) / r) as Scalar);
        }
        t.set(Slot::P0, 0, self.p0);
        t.set(Slot::Dp0dt, 0, self.dp0dt);
        t.set(Slot::InvGammaP0, 0, 1.0 / (self.props.gamma * self.p0));
        t.set(Slot::CpP0PerRs, 0, self.props.cp * self.p0 / rs);
        t
    }

    /// [`MachReport::volume_mean`] to the bit of [`mach_number`]'s, whose sum
    /// runs cell after cell: one block of the card adds in that order. Some
    /// 20 ns a cell, so it is for the steps that print it.
    pub fn mean_mach(&mut self, gpu: &Gpu, u: &GpuVectorField, t: &GpuScalarField) -> Result<Scalar> {
        let n = self.check_scanned("GasState::mean_mach", &[u.f.len(), t.f.len()])?;
        let gamma_rs: Scalar = self.props.gamma * self.props.r_s();
        let (nl, m) = (n as Label, self.m);
        let k = self.scan_kernels(gpu)?;
        if k.m_v.is_none() {
            k.m_v = Some(gpu.zeros(n)?);
        }
        let mv = k.m_v.as_mut().expect("made above");
        // SAFETY: every field holds `n` values.
        unsafe {
            gpu.stream()
                .launch_builder(&k.terms)
                .arg(&mut *mv)
                .arg(&u.f)
                .arg(&t.f)
                .arg(&m.v)
                .arg(&gamma_rs)
                .arg(&nl)
                .launch(cfg_for(n))?;
            gpu.stream().launch_builder(&k.mean).arg(&mut k.mean_out).arg(&*mv).arg(&m.v).arg(&nl).launch(solver::one_block())?;
        }
        Ok(gpu.download(&k.mean_out)?[0] as Scalar)
    }
}

// ==========================================================================
//  §93.5  The Mach number a low-Mach run prints and refuses on
// ==========================================================================

/// SPEC-LIT §93.5: the Mach number of a low-Mach run, from cell values.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MachReport {
    /// The largest cell Mach number, (93.6) over the cells. A NaN never
    /// becomes it (the comparison is a plain `>`), so a field whose every
    /// cell is NaN leaves this at `-inf` and the mean carries the NaN.
    pub max: Scalar,
    /// The cell that holds [`Self::max`].
    pub cell_of_max: usize,
    /// The volume-weighted mean over the cells, (93.7).
    pub volume_mean: Scalar,
}

/// SPEC-LIT §93.5 (*DESIGN*): above this the §25 premise is no longer a
/// description of the run. At `M = 0.3` the isentropic density ratio
/// `rho/rho0 = (1 + 0.2 M^2)^-2.5` is already `0.956` for `gamma = 1.4` -
/// a 4.4 % density change, which is where "Mach much less than 1" stops
/// describing what the run is doing to the equations it solves.
pub const LOW_MACH_LIMIT: Scalar = 0.3;

/// (93.6)-(93.7) on host slices: `M_P = |u_P| / sqrt(gamma R_s T_P)`, the
/// max by a plain `>` so a NaN never becomes the max, and
/// `volume_mean = sum(M_P V_P) / sum(V_P)`. `Err` (message begins
/// `mach_number:`) when the three lengths differ or are zero; never `Err`
/// on the VALUES - a non-positive `T_P` gives a NaN `M_P`, the plain `>`
/// leaves it out of the max, and the mean carries it through as a NaN,
/// which is the honest answer for a temperature the gas law cannot stand
/// behind. `gamma R_s T_P` is not guarded: [`GasProperties::validate`]
/// does not bound `gamma` either.
pub fn mach_number(
    props: &GasProperties,
    u: &[Vec3],
    t: &[Scalar],
    v: &[Scalar],
) -> Result<MachReport> {
    if u.is_empty() || u.len() != t.len() || u.len() != v.len() {
        return Err(Error::Config(format!(
            "mach_number: {} velocity, {} temperature and {} volume value(s); \
             the three slices must be the same non-zero length",
            u.len(),
            t.len(),
            v.len()
        )));
    }
    let rs = props.r_s();
    let mut max = Scalar::NEG_INFINITY;
    let mut cell_of_max = 0usize;
    let mut m_sum = 0.0;
    let mut v_sum = 0.0;
    for (i, ((ut, &tt), &vv)) in u.iter().zip(t).zip(v).enumerate() {
        let speed = (ut.x * ut.x + ut.y * ut.y + ut.z * ut.z).sqrt();
        let m = speed / (props.gamma * rs * tt).sqrt();
        if m > max {
            max = m;
            cell_of_max = i;
        }
        m_sum += m * vv;
        v_sum += vv;
    }
    Ok(MachReport { max, cell_of_max, volume_mean: m_sum / v_sum })
}

/// SPEC-LIT §93.6: `Err(Error::Refused)` when `r.max > LOW_MACH_LIMIT` and the
/// run is strict; under `-permissive` one [`contract::warn_once`] and
/// `Ok(())`. `when` names the moment ("the initial field", "step 12").
pub fn refuse_above_low_mach(r: &MachReport, when: &str) -> Result<()> {
    if r.max <= LOW_MACH_LIMIT {
        return Ok(());
    }
    if !contract::permissive() {
        return Err(Error::Refused(format!(
            "ofgpu-lowmach: max Mach number {:.3} at cell {} ({}) is above {}; \
             SPEC-LIT §25's formulation filters acoustics on the premise M << 1 \
             (p~ << p0), and at M = 0.3 the isentropic density ratio \
             rho/rho0 = (1 + 0.2 M^2)^-2.5 is already 0.956, a 4.4 % density \
             change. The run stops (SPEC-LIT §93.6); -permissive continues \
             with a warning. ofgpu-compressible solves this flow with the \
             full gas law (SPEC-LIT §122-§127)",
            r.max, r.cell_of_max, when, LOW_MACH_LIMIT
        )));
    }
    contract::warn_once(
        "lowMach.machNumber",
        &format!(
            "-permissive: max Mach number {:.3} at cell {} ({}) is above {}; \
             SPEC-LIT §25's premise M << 1 no longer holds (at M = 0.3 \
             rho/rho0 = 0.956 already, a 4.4 % density change) and the \
             acoustic filtering is unjustified - continuing because \
             -permissive was given (SPEC-LIT §93.6); ofgpu-compressible \
             solves this flow with the full gas law (SPEC-LIT §122-§127)",
            r.max, r.cell_of_max, when, LOW_MACH_LIMIT
        ),
    );
    Ok(())
}

// ==========================================================================
//  §18 / §26  The source registry
// ==========================================================================

/// The volumetric sources on the energy equation - SPEC-LIT S18 specialised
/// to S26's units (W/m3 explicit, W/(m3 K) implicit).
///
/// Every model with a volumetric heat term pushes its contribution in in
/// every outer iteration; this struct sums them and knows nothing else about
/// any of them - which is the whole point (the module doc's hook that keeps
/// those models out of this file).
pub struct EnergySources {
    /// `[n_local]` W/m3, explicit - `q'''_c`, `-div(q_r)`, ... (SPEC-LIT
    /// 139.1: `n_cells + n_halo`, launched over the `n` owned cells).
    q: DevBuf<Scalar>,
    /// `[n_local]` W/(m3 K), implicit sink, `<= 0` per cell (Patankar S4.2).
    /// The caller guarantees the sign; nothing here can check it without a
    /// device-side reduction on every registration, which would turn a
    /// cheap accumulate into a synchronising one.
    sp: DevBuf<Scalar>,

    fldk: FieldKernels,
    ek: EnergyKernels,
    solk: SolverKernels,
    dot_out: DevBuf<Scalar>,
    /// Scratch for the two-stage reduction - SPEC-LIT `MAX_REDUCE_BLOCKS`'s
    /// value in `src/solver.rs`, duplicated here because that constant is
    /// private to its module and this is the only other reduction in the
    /// crate that does not already own a [`crate::solver::SolverWorkspace`].
    partials: DevBuf<Acc>,

    /// **SPEC-LIT 133.9.** The two meters CHR-10b's chemistry terms are
    /// registered through, `[n_cells]` W/m3 each: the split step's heat
    /// release (133.16) and the species-enthalpy diffusion (133.17). Each
    /// registration adds into `q` AND into its meter, so the solver sees one
    /// `Q` (S25.1's) and [`Energy::assembly_budget`] can say how much of it
    /// was which. `None` until [`EnergySources::use_meters`] is called; a
    /// registry without meters runs exactly the launches it ran before.
    meters: Option<[DevBuf<Scalar>; 2]>,

    /// **SPEC-LIT 137.4.** `[n_cells]` scratch for (137.4)'s
    /// `Q_c = q_c + sp_c T_c`: `constraint_q` writes it when a sink is
    /// live, so the target divergence and the power balance read the
    /// sink-coupled source without overwriting `q` itself.
    q_div: DevBuf<Scalar>,
    /// `sp` carries a registered implicit sink (SPEC-LIT 137.4).
    sink_live: bool,
    /// `q_div` holds a current `sp*T + q` (SPEC-LIT 137.4).
    q_div_valid: bool,

    n: usize,

    /// SPEC-LIT 139.1: the buffer length the cell fields have -
    /// `n_cells + n_halo`. Launches count `n` owned cells only.
    n_local: usize,
}

const REDUCE_PARTIALS: usize = 1024;

/// Which of [`EnergySources`]'s meters a registration goes to (SPEC-LIT
/// 133.9), and its index in `meters`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Meter {
    /// (133.16), the split step's `Q_chem`.
    HeatRelease = 0,
    /// (133.17), `-Σ_m Γ_m . grad h_m`.
    EnthalpyDiffusion = 1,
}

impl EnergySources {
    pub fn new(gpu: &Gpu, m: &GpuMesh) -> Result<Self> {
        let n = m.n_cells;
        let n_local = m.n_local().max(1);
        Ok(Self {
            q: gpu.zeros(n_local)?,
            sp: gpu.zeros(n_local)?,
            fldk: FieldKernels::new(gpu)?,
            ek: EnergyKernels::new(gpu)?,
            solk: SolverKernels::new(gpu)?,
            dot_out: gpu.zeros(1)?,
            partials: gpu.zeros(REDUCE_PARTIALS)?,
            meters: None,
            q_div: gpu.zeros(n_local)?,
            sink_live: false,
            q_div_valid: false,
            n,
            n_local,
        })
    }

    /// Zero both accumulators, and the meters when there are any. Call once
    /// at the top of every outer iteration, before the sources and radiation
    /// register - otherwise a source from two iterations ago is still being
    /// added in.
    pub fn clear(&mut self, gpu: &Gpu) -> Result<()> {
        field_ops::set_field(gpu, &self.fldk, &mut self.q, 0.0, self.n)?;
        field_ops::set_field(gpu, &self.fldk, &mut self.sp, 0.0, self.n)?;
        if let Some(meters) = &mut self.meters {
            for m in meters.iter_mut() {
                field_ops::set_field(gpu, &self.fldk, m, 0.0, self.n)?;
            }
        }
        // A cleared registry has no sink in `sp` and no current `q_div`
        // (SPEC-LIT 137.4); the next `constraint_q` reads plain `q`.
        self.sink_live = false;
        self.q_div_valid = false;
        Ok(())
    }

    /// **SPEC-LIT 133.9.** Give the registry its two meters, zeroed: the
    /// heat release and the species-enthalpy diffusion. Allocates once
    /// (SPEC-LIT §81); a second call keeps the meters it has.
    pub fn use_meters(&mut self, gpu: &Gpu) -> Result<()> {
        if self.meters.is_none() {
            // SPEC-LIT 139.1: cell buffers, so they carry the halo like the
            // accumulators they mirror.
            self.meters = Some([gpu.zeros(self.n_local)?, gpu.zeros(self.n_local)?]);
        }
        Ok(())
    }

    fn register_metered(&mut self, gpu: &Gpu, which: Meter, contribution: &DevBuf<Scalar>) -> Result<()> {
        let who = match which {
            Meter::HeatRelease => "register_heat_release",
            Meter::EnthalpyDiffusion => "register_enthalpy_diffusion",
        };
        self.check_len(contribution, who)?;
        let Some(meters) = &mut self.meters else {
            return Err(Error::Config(format!(
                "EnergySources::{who}: the registry has no meters; call use_meters once \
                 before the loop (SPEC-LIT 133.9)"
            )));
        };
        self.ek.accumulate(gpu, &mut meters[which as usize], contribution, self.n)?;
        self.ek.accumulate(gpu, &mut self.q, contribution, self.n)
    }

    /// `q += contribution` and the heat-release meter `+= contribution`,
    /// W/m3: the split chemistry step's (133.16), SPEC-LIT 133.9. Refused
    /// by name without [`Self::use_meters`].
    pub fn register_heat_release(&mut self, gpu: &Gpu, contribution: &DevBuf<Scalar>) -> Result<()> {
        self.register_metered(gpu, Meter::HeatRelease, contribution)
    }

    /// `q += contribution` and the enthalpy-diffusion meter `+=
    /// contribution`, W/m3: (133.17), SPEC-LIT 133.9. Refused by name
    /// without [`Self::use_meters`].
    pub fn register_enthalpy_diffusion(&mut self, gpu: &Gpu, contribution: &DevBuf<Scalar>) -> Result<()> {
        self.register_metered(gpu, Meter::EnthalpyDiffusion, contribution)
    }

    /// The heat-release meter (SPEC-LIT 133.9), or `None` without meters.
    pub fn heat_release(&self) -> Option<&DevBuf<Scalar>> {
        self.meters.as_ref().map(|m| &m[Meter::HeatRelease as usize])
    }

    /// The species-enthalpy-diffusion meter (SPEC-LIT 133.9), or `None`
    /// without meters.
    pub fn enthalpy_diffusion(&self) -> Option<&DevBuf<Scalar>> {
        self.meters.as_ref().map(|m| &m[Meter::EnthalpyDiffusion as usize])
    }

    fn check_len(&self, contribution: &DevBuf<Scalar>, who: &str) -> Result<()> {
        if contribution.len() < self.n {
            return Err(Error::Config(format!(
                "EnergySources::{who}: contribution has {} elements, the \
                 mesh has {} cells",
                contribution.len(),
                self.n
            )));
        }
        Ok(())
    }

    /// `q += contribution`, W/m3 - a heater's `Q_dot/V`, a radiative
    /// source, or anything else that is a volumetric power density with a
    /// definite sign.
    pub fn register_explicit(&mut self, gpu: &Gpu, contribution: &DevBuf<Scalar>) -> Result<()> {
        self.check_len(contribution, "register_explicit")?;
        self.ek.accumulate(gpu, &mut self.q, contribution, self.n)
    }

    /// `sp += contribution`, W/(m3 K). The caller's `contribution` must be
    /// `<= 0` everywhere (Patankar S4.2 / SPEC-LIT S3.4, S18) - a positive
    /// entry would make the energy matrix's diagonal less dominant instead of
    /// more, which [`crate::fv::fvm_sp`] documents and does not itself guard
    /// against either.
    pub fn register_implicit_sink(&mut self, gpu: &Gpu, contribution: &DevBuf<Scalar>) -> Result<()> {
        self.check_len(contribution, "register_implicit_sink")?;
        self.ek.accumulate(gpu, &mut self.sp, contribution, self.n)?;
        self.sink_live = true;
        Ok(())
    }

    pub fn q(&self) -> &DevBuf<Scalar> {
        &self.q
    }

    pub fn sp(&self) -> &DevBuf<Scalar> {
        &self.sp
    }

    /// **SPEC-LIT 137.4.** The source term the energy constraint reads:
    /// `q` alone while no implicit sink is registered - no launch, the
    /// same buffer [`Self::q`] hands back - and (137.4)'s
    /// `Q_c = q_c + sp_c T_c` in scratch once one is. A sink enters the
    /// matrix through the `sp*T` diagonal and the right-hand side through
    /// `q`, so the divergence that sizes the pressure equation and the
    /// power balance must see both halves at the T they are coupled to,
    /// not `q` alone. `clear` drops both halves.
    pub fn constraint_q(&mut self, gpu: &Gpu, t: &DevBuf<Scalar>) -> Result<&DevBuf<Scalar>> {
        if !self.sink_live {
            return Ok(&self.q);
        }
        field_ops::copy_field(gpu, &self.fldk, &mut self.q_div, &self.sp, self.n)?;
        field_ops::multiply_field(gpu, &self.fldk, &mut self.q_div, t, self.n)?;
        field_ops::add_field(gpu, &self.fldk, &mut self.q_div, &self.q, self.n)?;
        self.q_div_valid = true;
        Ok(&self.q_div)
    }

    /// `integral(Q) dV` over the whole domain, in watts - SPEC-LIT S25.2's
    /// `integral(Q) dV` and exactly what [`GasState::advance_p0`] wants for
    /// `total_q`. One reduction, one 8-byte transfer.
    pub fn total_q(&mut self, gpu: &Gpu, m: &GpuMesh) -> Result<Scalar> {
        if self.n == 0 {
            return Ok(0.0);
        }
        // The same source the constraint reads (SPEC-LIT 137.4): with a
        // sink live, the last `constraint_q`'s `q_div`, else plain `q`.
        let q = if self.q_div_valid { &self.q_div } else { &self.q };
        solver::device_dot(gpu, &self.solk, &mut self.dot_out, q, &m.v, &mut self.partials, self.n)?;
        if step_graph::recording(gpu) {
            step_graph::leave(gpu, Left::SourceQ, &self.dot_out, 1)?;
            return Ok(0.0);
        }
        Ok(gpu.download(&self.dot_out)?[0])
    }
}

// ==========================================================================
//  §26  Controls
// ==========================================================================

/// Everything the energy equation reads out of a case - the S26 analogue of
/// [`crate::momentum::MomentumControls`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyControls {
    pub t_solver: SolverControls,
    pub t_relax: Scalar,

    /// This field's own `divSchemes` entry, `div(phi,T)`. Unlike every other
    /// equation in this crate, `bounded` is not read from it: SPEC-LIT S26
    /// makes the bounded correction PHYSICS for a variable-density flow, not
    /// an optional stabiliser, so [`Energy`] applies it unconditionally
    /// whatever this entry says (see the module doc).
    pub div_scheme: DivEntry,

    pub grad_scheme: GradScheme,
    pub sn_grad: SnGradScheme,
    pub n_non_orth_correctors: usize,

    /// `ddtSchemes` for `T`. Reconciled against what a `rho*cp`-weighted ddt
    /// can actually do in [`Energy::new`] - see its doc.
    pub ddt: DdtScheme,
    pub steady: bool,
    pub delta_t: Scalar,
}

impl Default for EnergyControls {
    fn default() -> Self {
        Self {
            t_solver: SolverControls::default(),
            t_relax: 0.7,
            div_scheme: DivEntry::default(),
            grad_scheme: GradScheme::GAUSS,
            sn_grad: SnGradScheme::Corrected,
            n_non_orth_correctors: 0,
            ddt: DdtScheme::SteadyState,
            steady: true,
            delta_t: 1.0,
        }
    }
}

impl EnergyControls {
    pub fn r_delta_t(&self) -> Scalar {
        if self.steady {
            0.0
        } else {
            1.0 / self.delta_t
        }
    }

    fn validate(&self) -> Result<()> {
        if !(self.t_relax > 0.0 && self.t_relax <= 1.0) {
            return Err(Error::Config(format!(
                "relaxationFactors/equations/T is {}; implicit \
                 under-relaxation needs 0 < alpha <= 1 (SPEC-LIT S5.2)",
                self.t_relax
            )));
        }
        if !self.steady && !(self.delta_t > 0.0) {
            return Err(Error::Config(format!(
                "deltaT is {} but the energy equation is transient",
                self.delta_t
            )));
        }
        Ok(())
    }
}

/// SPEC-LIT S13.4 applied to the one restriction this module's `rho*cp`
/// ddt has that a plain scalar's does not: there is no rho-weighted
/// local-step kernel (`localEuler`, S13.2) and no rho-weighted theta method
/// (`CrankNicolson`, S13.1) yet. `steadyState`, `Euler` and `backward` (at
/// any step ratio, via [`crate::timescheme::fvm_ddt_rho`]) are unaffected.
fn reconcile_ddt(scheme: DdtScheme) -> Result<DdtScheme> {
    match scheme {
        DdtScheme::SteadyState | DdtScheme::Euler | DdtScheme::Backward => Ok(scheme),
        DdtScheme::LocalEuler => contract::unsupported_note(
            "ddtSchemes/T",
            "localEuler",
            &["steadyState", "Euler", "backward"],
            "the energy equation is rho*cp-weighted (SPEC-LIT S26) and \
             crate::timescheme::fvm_ddt_local has no rho-weighted \
             counterpart; localEuler is available on U, k and epsilon/omega \
             but not yet on T",
            "Euler",
            DdtScheme::Euler,
        ),
        DdtScheme::CrankNicolson(_) => contract::unsupported_note(
            "ddtSchemes/T",
            "CrankNicolson",
            &["steadyState", "Euler", "backward"],
            "the theta method (SPEC-LIT S13.1) has to scale the spatial \
             operator before the boundary fold and be relaxed afterwards \
             (crate::timescheme::apply_theta); this module does not wire \
             that up for a rho*cp-weighted equation yet",
            "Euler",
            DdtScheme::Euler,
        ),
    }
}

// ==========================================================================
//  §59  The conjugate retarget - opt-in, and everything it needs
// ==========================================================================

/// SPEC-LIT §100.10: a fluid's molecular conductivity as a curve in `T`,
/// evaluated on the device every [`Energy::update_k_eff`].
struct ConductivityCurve {
    dev: crate::properties::DeviceProperty,
    kern: crate::properties::PropertyKernels,
    /// The JSON path a refusal names.
    path: String,
    /// The cells and boundary faces it is evaluated on - the fluid prefix of
    /// §47.4's numbering. The rest of `k` stays zero, and (S59.3) masks every
    /// face it reaches.
    n_cells: usize,
    n_bf: usize,
    /// `k(T)` per cell and per boundary face.
    k: GpuScalarField,
    /// `k` interpolated linearly onto every face.
    k_face: GpuSurfaceScalarField,
}

/// SPEC-LIT 133.8 (CHR-10a): a per-cell `cp`, J/(kg K), in place of
/// [`GasProperties::cp`] in the ddt row (133.13) and the convection row
/// (133.14). Set by [`Energy::set_cp_field`]; `None` is the constant path.
struct CpField {
    /// `cp` per cell (`f`) and per boundary face (`bf`).
    cp: GpuScalarField,
    /// (133.14)'s `cp_f`: `cp` interpolated linearly onto every face, once,
    /// when the field is set.
    cp_face: GpuSurfaceScalarField,
}

/// What [`Energy`] needs in order to run over SPEC-LIT §47.4's concatenated
/// fluid+solid thermal mesh - SPEC-LIT §59.
///
/// **Every array here is a blend operand or a mask.** There is no second
/// assembly path: §26's term list, term order and kernel launches are
/// untouched, and the whole of §59 is (S59.3)'s four elementwise blends plus
/// the interface kernel §47.2 already owns.
///
/// `None` on an [`Energy`] that was never handed one, which is the *first*
/// of the three things SPEC-LIT §59.5 owes in place of §47.11's
/// "`energy.rs` is not modified at all".
pub struct ConjugateEnergy {
    /// `[n_cells]` exactly `1.0` in a fluid cell, exactly `0.0` in a solid
    /// one. Not a fraction and never anything between: (S59.3)'s claim that
    /// the blend is bitwise the identity on the side it keeps rests on this
    /// being exactly one.
    cell_fluid: DevBuf<Scalar>,
    /// `[n_cells]` `rho_s c_s` in a solid cell, exactly `0.0` in a fluid one.
    solid_rho_c: DevBuf<Scalar>,

    /// `[n_if]` `1.0` on an internal face whose two cells are both fluid,
    /// `0.0` otherwise. A fluid/solid internal face does not exist - the two
    /// regions are separate blocks and the interface is a boundary face on
    /// each side (§47.4) - so this really is a clean split.
    face_fluid: DevBuf<Scalar>,
    /// `[n_bf]` `1.0` on a fluid boundary face, INCLUDING the fluid side of
    /// an interface, whose conductance is `k_eff Delta` (§47.6). `0.0` on
    /// every solid boundary face.
    b_face_fluid: DevBuf<Scalar>,
    /// `[n_bf]` [`Self::b_face_fluid`] with the interface faces taken out.
    ///
    /// The two masks differ on exactly the interface faces, and they have to.
    /// The CONDUCTANCE blend keeps a fluid interface face, because §47.6's
    /// `C_A` there IS `k_eff Delta`; the CONVECTIVE mask drops it, because no
    /// mass crosses a fluid/solid interface and a flux that appeared there
    /// would convect heat through a wall. Using one mask for both would
    /// either make the interface adiabatic or leave that hole open, and this
    /// is the second one closed - `Energy` enforces it rather than trusting
    /// the driver to hand over a `phi` that is already zero there.
    b_face_conv: DevBuf<Scalar>,

    /// `[n_if]` §46's `Dhat_f/Delta_f` on a solid face, exactly `0.0` on a
    /// fluid one.
    solid_gamma: DevBuf<Scalar>,
    /// `[n_bf]` the same on the boundary.
    b_solid_gamma: DevBuf<Scalar>,
    /// `[n_bf]` §46's cell-to-face conductance `Dhat_b/|Sf|` on a solid face,
    /// exactly `0.0` on a fluid one - the other half of (S59.5).
    b_solid_cond: DevBuf<Scalar>,

    /// `[n_bf]` the blended conductance (S59.5) the interface triple is built
    /// from, rebuilt from the live `k_eff` every [`Energy::update_k_eff`].
    b_cond: DevBuf<Scalar>,

    /// §47.2's one kernel, writing both sides of every pair.
    interfaces: ConjugateInterfaces,

    /// Cell and boundary-face counts of the FLUID block, for the prefix copy
    /// of §59.4.
    n_fluid_cells: usize,
    n_fluid_boundary_faces: usize,
    /// `[n_bf]` true on an interface face - kept on the host, for the
    /// one-condition-per-face refusals of §59.6.
    interface_face: Vec<bool>,
}

impl ConjugateEnergy {
    /// The per-boundary-face conductance `C`, W/(m^2 K), as of the last
    /// [`Energy::correct`] - SPEC-LIT (S59.5). Exposed for the gates.
    pub fn conductance(&self) -> &DevBuf<Scalar> {
        &self.b_cond
    }

    pub fn interfaces(&self) -> &ConjugateInterfaces {
        &self.interfaces
    }

    pub fn interfaces_mut(&mut self) -> &mut ConjugateInterfaces {
        &mut self.interfaces
    }

    /// Cells `[0, n)` of the concatenated mesh are the fluid block - §47.4.
    pub fn n_fluid_cells(&self) -> usize {
        self.n_fluid_cells
    }

    pub fn n_fluid_boundary_faces(&self) -> usize {
        self.n_fluid_boundary_faces
    }

    pub fn is_interface_face(&self, bf: usize) -> bool {
        self.interface_face.get(bf).copied().unwrap_or(false)
    }
}

// ==========================================================================
//  §26  The energy equation
// ==========================================================================

/// The temperature equation, `rho cp`-weighted, resident on the device -
/// SPEC-LIT S26:
///
/// ```text
/// rho cp [ ddt(T) + div(phi_m, T) - T*div(u) ] = laplacian(k_eff, T)
///                                                 + q'''_c - div(q_r) + dp0/dt
/// k_eff = k + rho cp nu_t / Pr_t
/// phi_m = cp * rho_f * phi                (the mass flux, scaled by cp so
///                                           ddt and convection carry the
///                                           SAME weight, S26)
/// ```
///
/// Also exposes [`Energy::target_divergence`], S25.1's `(div u)_target`,
/// which is the one number [`crate::simple::Simple`]'s pressure equation
/// needs from this module.
/// Which of [`Energy::assemble`]'s terms an assembly stops after.
///
/// [`AssemblyStage::All`] is the whole equation and is the ONLY variant the
/// solver itself ever uses; the shorter prefixes exist so
/// [`Energy::assembly_budget`] can difference them and get one term's domain
/// integral at a time (SPEC-LIT S32.5.5's specified experiment). The order of
/// the variants is the order [`Energy::assemble_prefix`] adds the terms in,
/// and the derived `Ord` is what the prefix test compares against - moving a
/// variant moves the assembly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum AssemblyStage {
    /// `ddt(rho cp, T)` alone.
    Ddt,
    /// ... plus `div(phi_m, T)`.
    Convection,
    /// ... plus SPEC-LIT S26's `-T div(u)`, `fvm_div_bounded_correction`.
    BoundedCorrection,
    /// ... plus the convection scheme's own deferred correction, if it has one.
    SchemeCorrection,
    /// ... plus `laplacian(k_eff, T)` and its non-orthogonal correction.
    Laplacian,
    /// ... plus the S18 source registry, `fvm_su`/`fvm_sp`.
    Sources,
    /// ... plus `dp0/dt`. The complete equation - what [`Energy::assemble`]
    /// builds.
    All,
}

/// SPEC-LIT S26's energy equation, term by term, as domain integrals in
/// WATTS - what [`Energy::assembly_budget`] measures. See that function for
/// the sign convention (an entry `+x` is `x` watts the assembled left-hand
/// side takes out of the domain) and for how each entry is formed.
///
/// DIAGNOSTIC. Nothing in the solver reads this.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EnergyBudget {
    /// `rho cp ddt(T)` - identically zero in a steady run.
    pub ddt_w: f64,
    /// `div(phi_m, T)`, the implicit convection, with its boundary faces.
    /// Zero to round-off on a domain closed by walls and cyclic pairs, where
    /// the face fluxes telescope.
    pub convection_w: f64,
    /// **The term S32.5.5 asked for**: `-Sum_c cp T_c (div phi_m)_c V_c`,
    /// S3.1's bounded correction written on the MASS flux. On a steady closed
    /// domain this IS the energy-balance gap (S26.1), because every other
    /// entry above telescopes.
    pub bounded_correction_w: f64,
    /// The deferred correction of a scheme above first order - explicit, so
    /// it lands in the source; also telescopes.
    pub scheme_correction_w: f64,
    /// `-laplacian(k_eff, T)`, i.e. MINUS the conductive heat the walls put
    /// in, which is why a heated domain shows this negative.
    pub laplacian_w: f64,
    /// Minus the S18 registry's integrated power - a thermostat REMOVING
    /// heat therefore shows here as positive.
    pub sources_w: f64,
    /// Minus `dp0/dt` integrated over the domain; zero in an open domain.
    pub dp0dt_w: f64,
    /// The sum of every entry above: the domain row-sum residual of the
    /// equation the solver actually solved. Round-off, or the split above is
    /// not a split of anything.
    pub residual_w: f64,
    /// [`Self::bounded_correction_w`] formed a second, independent way -
    /// straight off a matrix holding only that correction - as a check that
    /// differencing two prefixes measured what it claims to.
    pub bounded_correction_direct_w: f64,
    /// `Sum_c (div phi_m)_c V_c / cp`, the domain net MASS outflow in kg/s.
    /// The unweighted version of the same defect: zero iff the discrete mass
    /// flux is conservative.
    pub net_mass_flux_kg_per_s: f64,
    /// `Sum_c |(div phi_m)_c| V_c / cp`, kg/s. What
    /// [`Self::net_mass_flux_kg_per_s`] cancels: a flux can be globally
    /// conservative and still leave every cell individually out of balance,
    /// and it is the LOCAL imbalance that
    /// [`Self::bounded_correction_w`] weights by `T`.
    pub mass_flux_divergence_l1_kg_per_s: f64,
    /// `max_c |(div phi_m)_c| V_c / cp`, kg/s - the worst single cell.
    pub mass_flux_divergence_max_kg_per_s: f64,

    /// The PRESCRIBED half of [`Self::bounded_correction_w`]:
    /// `-cp Sum_c rho_c T_c (Sum_f +-phi_f)_c`, the part of the mass-flux
    /// divergence that is `rho_P` times the VOLUMETRIC divergence the S25.3
    /// pressure equation solves for. `cp rho T = gamma p0/(gamma-1)` is a
    /// CONSTANT at fixed `p0` (ideal gas), so this is that constant times a
    /// telescoping sum and is ZERO to round-off on a closed domain, whatever
    /// `(div u)_target` is.
    pub bounded_correction_prescribed_w: f64,
    /// The RESIDUAL half: `-cp Sum_c T_c (Sum_f +-(rho_f - rho_c) phi_f)_c`,
    /// the discrete `-T u.grad(rho)`. [`Self::bounded_correction_w`] minus
    /// [`Self::bounded_correction_prescribed_w`].
    pub bounded_correction_residual_w: f64,
    /// `-cp Sum_c rho_c T_c V_c (div u)_target,c`, i.e. the same prescribed
    /// half evaluated on the target field itself rather than on the flux the
    /// pressure solve realised. Its difference from
    /// [`Self::bounded_correction_prescribed_w`] is what the pinned
    /// (singular) pressure equation's compatibility fix-up absorbed.
    pub target_divergence_w: f64,

    /// **SPEC-LIT 133.9**, the heat-release meter: `-Sum_c Q_chem,c V_c`,
    /// the part of [`Self::sources_w`] the split chemistry step registered
    /// through [`EnergySources::register_heat_release`] (133.16). Zero on a
    /// registry without meters.
    pub heat_release_w: f64,
    /// **SPEC-LIT 133.9**, the enthalpy-diffusion meter: `-Sum_c Q_hd,c
    /// V_c`, the part of [`Self::sources_w`] registered through
    /// [`EnergySources::register_enthalpy_diffusion`] (133.17). Zero on a
    /// registry without meters.
    pub enthalpy_diffusion_w: f64,
}

/// SPEC-LIT 120.8's device half: the thermal faces' parameters, uploaded ONCE
/// by [`Energy::set_thermal_walls`] - f64 in both builds, so no per-iteration
/// cast can drift - and rewritten per lump by
/// [`Energy::advance_lumped_masses`] through the two host mirrors.
struct DeviceThermalWalls {
    /// The faces, as flattened boundary-face indices, in the order
    /// [`crate::field_setup::thermal_walls`] produced.
    face: DevBuf<Label>,
    /// The same list on the host - `(120.8g)`'s area mean indexes it.
    face_host_list: Vec<Label>,
    h: DevBuf<f64>,
    t_inf: DevBuf<f64>,
    eps: DevBuf<f64>,
    r_layers: DevBuf<f64>,
    q_in: DevBuf<f64>,
    advective: DevBuf<Label>,
    n: usize,
    /// Host mirrors of `h` and `t_inf`, face order - what
    /// [`Energy::advance_lumped_masses`] rewrites and re-uploads.
    h_host: Vec<f64>,
    t_inf_host: Vec<f64>,
}

impl DeviceThermalWalls {
    /// A face position's flattened boundary-face index, host side - the
    /// lumps' `(120.8g)` area mean reads it.
    fn face_host(&self, i: usize) -> usize {
        self.face_host_list[i] as usize
    }
}

/// SPEC-LIT 120.8's host half of one `lumpedMassTemperature` patch: the two
/// f64 levels (120.8g) rotates, and whether the first step has run (the seed
/// holds `t_n = t_nm1 = t0` until then).
struct ThermalLump {
    mass_cp: f64,
    /// The patch area, summed in f64 - (120.8g)'s `A`.
    area: f64,
    t0: f64,
    t_n: f64,
    t_nm1: f64,
    started: bool,
    /// POSITIONS in [`DeviceThermalWalls`]' face list, face order - mapped
    /// once by [`Energy::set_thermal_walls`] from the lump's boundary faces.
    faces: Vec<usize>,
    /// Each face's area, in the same order.
    areas: Vec<f64>,
}

pub struct Energy<'m> {
    m: &'m GpuMesh,
    ctrl: EnergyControls,
    props: GasProperties,

    fvk: FvKernels,
    fldk: FieldKernels,
    lduk: LduKernels,
    solk: SolverKernels,
    tsk: TimeKernels,
    ek: EnergyKernels,

    ddt: Ddt,

    t: GpuScalarField,
    sources: EnergySources,

    a: GpuLduMatrix,
    ws: SolverWorkspace,

    /// `rho*cp` at the three time levels `ddt` needs - refreshed from
    /// [`GasState::rho`] at the top of every [`Energy::correct`].
    rho_cp: DevBuf<Scalar>,
    rho_cp0: DevBuf<Scalar>,
    rho_cp00: DevBuf<Scalar>,
    /// SPEC-LIT 105.17's `T* = 2 T^{n-1} - T^{n-2}`, written only under
    /// `backward` - the `T*` the three `rho*` levels divide by.
    t_star: DevBuf<Scalar>,

    rho_face: GpuSurfaceScalarField,
    nut_face: GpuSurfaceScalarField,
    k_eff_face: GpuSurfaceScalarField,
    /// `k_eff_f * |Sf|` - the laplacian's coefficient.
    k_eff_mag_sf: GpuSurfaceScalarField,

    /// `cp * rho_f * phi` - the mass flux this equation convects with.
    phi_conv: GpuSurfaceScalarField,

    /// SPEC-LIT S26.1: the conduction face flux `k_eff |Sf| snGrad(T)`,
    /// exactly the flux [`fv::fvm_laplacian`] assembles implicitly.
    cond_flux: GpuSurfaceScalarField,
    /// SPEC-LIT S26.1: `div(k_eff grad T)` per cell, W/m3 - the term S25.1's
    /// `Q` names and which [`Self::update_target_divergence`] folds in.
    cond_div: DevBuf<Scalar>,

    w: DevBuf<Scalar>,
    bw: DevBuf<Scalar>,
    grad_t: DevBuf<Vec3>,

    dp0dt_su: DevBuf<Scalar>,
    target_div: DevBuf<Scalar>,

    /// `kappa`/`E`/`C_mu` for [`Self::twd`] - SPEC-LIT S15.6: the same
    /// constants a case's momentum wall function uses, not a second set.
    /// [`WallFunctionCoeffs::default`] until [`Self::set_thermal_wall`] says
    /// otherwise.
    wall: WallFunctionCoeffs,
    /// The Jayatilleke thermal wall function's faces - SPEC-LIT S29.3.
    /// `None` until [`Self::set_thermal_wall`] is called, which is exactly
    /// what a case with no `thermalWallFunction` patch wants: every
    /// [`ThermalWallData`] launcher is skipped by [`Self::update_thermal_wall`]
    /// rather than run over zero faces.
    twd: Option<ThermalWallData>,

    /// SPEC-LIT §32.2's fixed wall heat flux faces - `T`'s own
    /// `fixedFluxTemperature` patch type, set by [`Self::set_fixed_flux_walls`].
    /// `None` until then, same "nothing to do" convention as [`Self::twd`].
    ffq_faces: Option<DevBuf<Label>>,
    ffq_n: usize,

    /// SPEC-LIT 120.8's thermal faces - the device buffers
    /// [`Self::set_thermal_walls`] uploads. `None` until then, the same
    /// "nothing to do" convention as [`Self::ffq_faces`].
    thermal: Option<DeviceThermalWalls>,
    /// SPEC-LIT 120.8's `lumpedMassTemperature` patches, host side - the
    /// two f64 levels (120.8g) rotates, and whether the first step has run.
    thermal_lumps: Vec<ThermalLump>,
    /// SPEC-LIT 120.8: whether [`Self::advance_lumped_masses`] has run for
    /// the step about to be solved - [`Self::correct`] refuses a lump whose
    /// coefficients were never set.
    lumps_ready: bool,

    /// SPEC-LIT §59's retarget onto §47.4's concatenated thermal mesh.
    ///
    /// `None` until [`Self::attach_conjugate`] is called, and that is the
    /// whole of §59.5's first claim: every statement §59 added to this file
    /// is behind a test of this field, so on the single-region path not one
    /// kernel launch, not one arithmetic operation and not one array read
    /// changes. The claim is not argued, it is measured - see
    /// `tests::a_one_region_fluid_retarget_is_bitwise_the_plain_energy`,
    /// which compares a whole run's `T`, `T_b` and all six matrix arrays.
    cht: Option<ConjugateEnergy>,

    /// SPEC-LIT §100.10: the fluid's conductivity curve. `None` is the
    /// constant `props.k` and every bit that path produced before.
    k_curve: Option<ConductivityCurve>,

    /// SPEC-LIT 133.8: the per-cell `cp` of the ddt and convection rows.
    /// `None` is the constant `props.cp` and every bit that path produced
    /// before.
    cp_field: Option<CpField>,
    /// What `energyCpRefused` says of its cells and of its boundary faces.
    cp_refused: Option<DevBuf<u64>>,

    /// SPEC-LIT 133.10: the (133.21) launch and its (133.22) partial sums,
    /// built the first time [`Self::update_target_divergence`] meets a gas
    /// with a mixture. `None` until then.
    mix: Option<MixConstraint>,

    /// SPEC-LIT 139.5 (PAR-11): `T`'s solve through a part's SPMD Krylov.
    /// `None` keeps [`crate::solver::solve`], and every launch this module
    /// ever made, bit for bit.
    route: Option<Box<dyn crate::momentum::ComponentRoute + 'm>>,
    /// SPEC-LIT 139.5: `T`'s halo + boundary evaluation on a part, over
    /// [`crate::distflow::RankCtx`]. `None` keeps the rank-local
    /// `correct_boundary_conditions` this module always ran.
    exchange: Option<Box<dyn crate::distflow::FlowExchange + 'm>>,
}

/// [`Energy`]'s half of SPEC-LIT 133.10: `energyMixtureConstraint`, the
/// constant `cp` it reads without a field, and the per-block sums of
/// `D V` and `V/γ` the last launch left.
struct MixConstraint {
    constraint: CudaFunction,
    /// `[1]`: `props.cp`, read at stride 0 when no `cp` field is set.
    cp_one: DevBuf<Scalar>,
    part_d: DevBuf<Acc>,
    part_g: DevBuf<Acc>,
    /// How many partials the last launch wrote; zero when the last target
    /// divergence was not a mixture's.
    nparts: usize,
}

impl<'m> Energy<'m> {
    pub fn new(gpu: &Gpu, m: &'m GpuMesh, ctrl: EnergyControls, props: GasProperties) -> Result<Self> {
        ctrl.validate()?;
        props.validate()?;

        let nif = m.n_internal_faces;
        let nbf = m.n_boundary_faces;
        let one = |k: usize| k.max(1);
        // SPEC-LIT 139.1: the cell buffers carry the halo (`n_local`); the
        // face buffers stay face-sized.
        let n_local = m.n_local();

        let scheme = reconcile_ddt(ctrl.ddt.reconciled(ctrl.steady))?;

        Ok(Self {
            m,
            ctrl,
            props,

            fvk: FvKernels::new(gpu)?,
            fldk: FieldKernels::new(gpu)?,
            lduk: LduKernels::new(gpu)?,
            solk: SolverKernels::new(gpu)?,
            tsk: TimeKernels::new(gpu)?,
            ek: EnergyKernels::new(gpu)?,

            ddt: Ddt::new(gpu, m, scheme, ctrl.delta_t, crate::timescheme::LtsControls::default())?,

            t: GpuScalarField::zeros(gpu, m, "T")?,
            sources: EnergySources::new(gpu, m)?,

            a: GpuLduMatrix::new(gpu, m)?,
            ws: SolverWorkspace::for_mesh(gpu, m)?,

            rho_cp: gpu.zeros(one(n_local))?,
            rho_cp0: gpu.zeros(one(n_local))?,
            rho_cp00: gpu.zeros(one(n_local))?,
            t_star: gpu.zeros(one(n_local))?,

            rho_face: GpuSurfaceScalarField::zeros(gpu, m, "rhoTf")?,
            nut_face: GpuSurfaceScalarField::zeros(gpu, m, "nutTf")?,
            k_eff_face: GpuSurfaceScalarField::zeros(gpu, m, "kEfff")?,
            k_eff_mag_sf: GpuSurfaceScalarField::zeros(gpu, m, "kEffMagSf")?,

            phi_conv: GpuSurfaceScalarField::zeros(gpu, m, "phiEnergy")?,
            cond_flux: GpuSurfaceScalarField::zeros(gpu, m, "qCondEnergy")?,
            cond_div: gpu.zeros(one(n_local))?,

            w: gpu.zeros(one(nif))?,
            bw: gpu.zeros(one(nbf))?,
            grad_t: gpu.zeros(one(n_local))?,

            dp0dt_su: gpu.zeros(one(n_local))?,
            target_div: gpu.zeros(one(n_local))?,

            wall: WallFunctionCoeffs::default(),
            twd: None,
            ffq_faces: None,
            ffq_n: 0,
            thermal: None,
            thermal_lumps: Vec::new(),
            lumps_ready: false,
            cht: None,
            k_curve: None,
            cp_field: None,
            cp_refused: None,
            mix: None,
            route: None,
            exchange: None,
        })
    }

    // ---- accessors ---------------------------------------------------

    pub fn controls(&self) -> &EnergyControls {
        &self.ctrl
    }

    pub fn props(&self) -> &GasProperties {
        &self.props
    }

    pub fn field(&self) -> &GpuScalarField {
        &self.t
    }

    pub fn field_mut(&mut self) -> &mut GpuScalarField {
        &mut self.t
    }

    pub fn sources_mut(&mut self) -> &mut EnergySources {
        &mut self.sources
    }

    /// [`Self::field`] and [`Self::sources_mut`] at once - the split borrow
    /// neither can give alone through `&mut Energy`. Exists for a caller
    /// that needs to read `T` WHILE registering onto `sources` - a wall
    /// stamp that reads `T`'s boundary field in the same call that registers
    /// its energy coupling, say.
    pub fn field_and_sources_mut(&mut self) -> (&GpuScalarField, &mut EnergySources) {
        (&self.t, &mut self.sources)
    }

    pub fn sources(&self) -> &EnergySources {
        &self.sources
    }

    pub fn matrix(&self) -> &GpuLduMatrix {
        &self.a
    }

    /// SPEC-LIT S25.1's `(div u)_target`, as of the last
    /// [`Energy::update_target_divergence`] - what
    /// [`crate::simple::Simple`]'s pressure equation subtracts.
    /// The boundary effective conductivity `k_eff` at each boundary face,
    /// as [`Self::update_k_eff`] last computed it - SPEC-LIT S50.7.
    ///
    /// **This accessor is the ONLY change SPEC-LIT S49/S50 makes to this
    /// file, and it computes nothing.** `crate::s2s`'s Robin triple (S50.12)
    /// needs `k_eff` at the wall because `fr = h/(h + k_eff Delta_b)` is a
    /// function of it (unlike S32.2's fixed-flux condition, where `fr = 0`
    /// makes `q/k_eff` exact whatever `k_eff` is). Handing the value out
    /// rather than letting the S2S model live inside `Energy` is what makes
    /// "the default is unmoved" provable from the diff rather than from an
    /// argument: no existing code path reads this, and nothing here writes
    /// anything new.
    ///
    /// It is zero until the first [`Self::correct`]; the S2S stamp guards on
    /// that, the same "degenerate until the kernel can run" convention
    /// `energyFixedFluxTemperature` follows.
    pub fn k_eff_wall(&self) -> &DevBuf<Scalar> {
        &self.k_eff_face.bf
    }

    /// `phi_conv = cp rho_f phi` - S26's mass flux this equation convects
    /// with, which (120.8h)'s Danckwerts inlet reads at its face (SPEC-LIT
    /// 120.8). Rebuilt by [`Self::update_conv_flux`] at the top of every
    /// [`Self::correct`].
    pub fn conv_flux(&self) -> &GpuSurfaceScalarField {
        &self.phi_conv
    }

    /// SPEC-LIT 133.8 (CHR-10a): from the next [`Self::correct`] on, the ddt
    /// row (133.13) and the convection row (133.14) weigh with this `cp`,
    /// J/(kg K): `cells` holds one value per cell and `boundary` one per
    /// boundary face (the face value (133.14) uses there). Both are copied,
    /// so the caller may overwrite its buffers; the face `cp_f` is
    /// interpolated here, once. A value that is not finite and positive, or a
    /// buffer shorter than the mesh, is refused by name and leaves the field
    /// as it was.
    ///
    /// What still reads [`GasProperties::cp`], as SPEC-LIT 133.8 states:
    /// `k_eff`'s turbulent part (S26, both `Pr_t` models), S25.1's target
    /// divergence and the S29.3 thermal wall function.
    pub fn set_cp_field(&mut self, gpu: &Gpu, cells: &DevBuf<Scalar>, boundary: &DevBuf<Scalar>) -> Result<()> {
        let m = self.m;
        let (n, nbf) = (m.n_cells, m.n_boundary_faces);
        for (what, buf, want) in [("cells", cells, n), ("boundary faces", boundary, nbf)] {
            if buf.len() < want {
                return Err(Error::Config(format!(
                    "Energy::set_cp_field: the cp field holds {} {what}, the mesh has {want} \
                     (SPEC-LIT 133.8)",
                    buf.len()
                )));
            }
        }
        // Judged on the card and read as two numbers (SPEC-LIT 81.17).
        if self.cp_refused.is_none() {
            self.cp_refused = Some(gpu.zeros(2)?);
        }
        let Self { cp_refused: Some(out), ek, .. } = self else { unreachable!("made above") };
        gpu.fill_zero(out)?;
        for (k, (values, len)) in [(cells, n), (boundary, nbf)].into_iter().enumerate() {
            if len == 0 {
                continue;
            }
            let nl = len as Label;
            // SAFETY: `len` values, checked above, and one place of two.
            unsafe {
                gpu.stream()
                    .launch_builder(&ek.cp_refused)
                    .arg(&mut out.slice_mut(k..k + 1))
                    .arg(values)
                    .arg(&nl)
                    .launch(cfg_for(len))?;
            }
        }
        if step_graph::recording(gpu) {
            step_graph::leave(gpu, Left::CpRefused, out, 2)?;
        } else {
            let bad = gpu.download(out)?;
            self.refuse_cp(gpu, [bad[0], bad[1]], cells, boundary)?;
        }
        let mut f = match self.cp_field.take() {
            Some(f) => f,
            None => CpField {
                cp: GpuScalarField::zeros(gpu, m, "cpField")?,
                cp_face: GpuSurfaceScalarField::zeros(gpu, m, "cpFieldf")?,
            },
        };
        field_ops::copy_field(gpu, &self.fldk, &mut f.cp.f, cells, n)?;
        field_ops::copy_field(gpu, &self.fldk, &mut f.cp.bf, boundary, nbf)?;
        fv::interpolate_linear(gpu, &self.fvk, &mut f.cp_face, &f.cp, m)?;
        self.cp_field = Some(f);
        Ok(())
    }

    /// The refusal of a cp field by what `energyCpRefused` left of it.
    fn refuse_cp(&self, gpu: &Gpu, bad: [u64; 2], cells: &DevBuf<Scalar>, boundary: &DevBuf<Scalar>) -> Result<()> {
        let m = self.m;
        for (what, bad, len, values) in
            [("cell", bad[0], m.n_cells, cells), ("boundary face", bad[1], m.n_boundary_faces, boundary)]
        {
            if bad != 0 {
                let i = len - bad as usize;
                return Err(Error::Config(format!(
                    "Energy::set_cp_field: the cp field is {} at {what} {i}; cp must be finite \
                     and positive, J/(kg K) (SPEC-LIT 133.8)",
                    gpu.download_part(values, i..i + 1)?[0]
                )));
            }
        }
        Ok(())
    }

    /// What a step that ran as a graph left for this equation to refuse
    /// (SPEC-LIT 81.17).
    pub fn end_of_graph(&self, gpu: &Gpu, end: &StepEnd) -> Result<()> {
        match (end.cp_refused, &self.cp_field) {
            (Some(bad), Some(f)) => self.refuse_cp(gpu, bad, &f.cp.f, &f.cp.bf),
            _ => Ok(()),
        }
    }

    /// SPEC-LIT 133.8: back to the constant [`GasProperties::cp`].
    pub fn clear_cp_field(&mut self) {
        self.cp_field = None;
    }

    /// SPEC-LIT 133.8: the per-cell `cp` [`Self::set_cp_field`] last set
    /// (cells in `f`, boundary faces in `bf`), or `None` on the constant
    /// path.
    pub fn cp_field(&self) -> Option<&GpuScalarField> {
        self.cp_field.as_ref().map(|f| &f.cp)
    }

    /// **SPEC-LIT 133.9**: the weight `w_c` of (133.16), `[n_cells]` J/(m3
    /// K) - the ddt row's current-level `rho cp`, refreshed from `gas` and
    /// the `cp` this equation holds exactly as [`Self::correct`] refreshes
    /// it: `rho_c cp_c` (or `rho_c props.cp`), and (133.13)'s `rho* cp`
    /// under backward. A heat release `w (T* - T°)/dt` on this weight makes
    /// the Euler row of a cell with no flux and `rho^n = rho^(n-1)` land on
    /// `T*`, which is (132.10)'s `Q_chem` in the equation's own currency.
    ///
    /// Call after the step is opened (time levels advanced) and after any
    /// [`Self::set_cp_field`] of this step, before [`Self::correct`]; the
    /// refresh `correct` runs then rewrites the same values.
    pub fn heat_release_weight(&mut self, gpu: &Gpu, gas: &GasState) -> Result<&DevBuf<Scalar>> {
        self.refresh_rho_cp(gpu, gas)?;
        Ok(&self.rho_cp)
    }

    /// SPEC-LIT §100.10: the molecular conductivity becomes the curve `p`,
    /// evaluated on the device at the current `T` of the first `n_cells`
    /// cells and `n_bf` boundary faces every [`Self::update_k_eff`].
    pub fn set_conductivity_curve(
        &mut self,
        gpu: &Gpu,
        path: &str,
        p: &crate::properties::Property,
        n_cells: usize,
        n_bf: usize,
    ) -> Result<()> {
        if self.props.pr_t_model == PrtModel::KaysCrawford {
            return Err(Error::Config(format!(
                "{path}: a conductivity curve with Pr_t = KaysCrawford - that branch \
                 is not built with a curve; use the constant Pr_t (SPEC-LIT 100.10)"
            )));
        }
        if n_cells > self.m.n_cells || n_bf > self.m.n_boundary_faces {
            return Err(Error::Config(format!(
                "{path}: {n_cells} cells and {n_bf} boundary faces asked of a mesh with {} \
                 and {} (SPEC-LIT 100.10)",
                self.m.n_cells, self.m.n_boundary_faces
            )));
        }
        self.k_curve = Some(ConductivityCurve {
            dev: crate::properties::DeviceProperty::upload(gpu, path, p)?,
            kern: crate::properties::PropertyKernels::new(gpu)?,
            path: path.to_string(),
            n_cells,
            n_bf,
            k: GpuScalarField::zeros(gpu, self.m, "kMol")?,
            k_face: GpuSurfaceScalarField::zeros(gpu, self.m, "kMolf")?,
        });
        Ok(())
    }

    /// SPEC-LIT §100.10: refused, naming the curve, its range and the
    /// temperatures reached, when any evaluation since the last call left the
    /// range. A read-back: between two corrections, never inside a captured
    /// region. A no-op without a curve.
    pub fn check_conductivity_range(&mut self, gpu: &Gpu) -> Result<()> {
        let Some(kc) = &mut self.k_curve else {
            return Ok(());
        };
        if !kc.dev.left_range(gpu)? {
            return Ok(());
        }
        kc.dev.clear_flag(gpu)?;
        let (lo, hi) = kc.dev.range();
        let t = gpu.download(&self.t.f)?;
        let tb = gpu.download(&self.t.bf)?;
        let (mut a, mut b) = (Scalar::INFINITY, Scalar::NEG_INFINITY);
        for x in t[..kc.n_cells].iter().chain(&tb[..kc.n_bf]) {
            a = a.min(*x);
            b = b.max(*x);
        }
        Err(Error::Config(format!(
            "{}: the fluid reached T in [{a}, {b}] K, which leaves the curve's range \
             [{lo}, {hi}] K - a curve is not extrapolated (SPEC-LIT 100.10)",
            kc.path
        )))
    }

    /// SPEC-LIT §100.10: write a rebuilt [`Conduction`] over the solid half of
    /// the attached blend - `solid_rho_c`, `solid_gamma`, `b_solid_gamma` and
    /// `b_solid_cond` - with the selection [`Self::attach_conjugate`] made.
    /// The fluid half and the masks do not move. Between two corrections.
    pub fn refresh_conjugate_solid(&mut self, gpu: &Gpu, tm: &ThermalMesh, cond: &Conduction) -> Result<()> {
        let h = &tm.host;
        let mut fluid_cell = vec![false; h.n_cells];
        for block in &tm.regions {
            if block.kind == RegionKind::Fluid {
                for c in block.cells() {
                    fluid_cell[c] = true;
                }
            }
        }
        let b_fluid = |bf: usize| fluid_cell[h.b_face_cells[bf] as usize];
        let solid_rho_c: Vec<Scalar> =
            (0..h.n_cells).map(|c| if fluid_cell[c] { 0.0 } else { cond.rho_c[c] }).collect();
        let solid_gamma: Vec<Scalar> = (0..h.n_internal_faces)
            .map(|f| if fluid_cell[h.owner[f] as usize] { 0.0 } else { cond.gamma_mag_sf[f] })
            .collect();
        let b_solid_gamma: Vec<Scalar> = (0..h.n_boundary_faces)
            .map(|bf| if b_fluid(bf) { 0.0 } else { cond.b_gamma_mag_sf[bf] })
            .collect();
        let b_solid_cond: Vec<Scalar> = (0..h.n_boundary_faces)
            .map(|bf| if b_fluid(bf) { 0.0 } else { cond.b_conductance[bf] })
            .collect();
        let Some(cht) = &mut self.cht else {
            return Err(Error::Config(
                "Energy::refresh_conjugate_solid: nothing is attached (SPEC-LIT 100.10)".to_string(),
            ));
        };
        gpu.write(&mut cht.solid_rho_c, &solid_rho_c)?;
        gpu.write(&mut cht.solid_gamma, &solid_gamma)?;
        gpu.write(&mut cht.b_solid_gamma, &b_solid_gamma)?;
        gpu.write(&mut cht.b_solid_cond, &b_solid_cond)
    }

    pub fn target_divergence(&self) -> &DevBuf<Scalar> {
        &self.target_div
    }

    /// Use this field's own `divSchemes` entry - SPEC-LIT S11.7.
    pub fn set_convection(&mut self, conv: DivEntry) {
        self.ctrl.div_scheme = conv;
    }

    /// Wire the Jayatilleke thermal wall function (SPEC-LIT S29.3) onto
    /// whichever faces `T`'s OWN patch type asked for -
    /// `crate::field::BcKind::ThermalWallFunction` - the S15.5 rule this
    /// crate already applies to `nut`/`epsilon`/`omega` extended to `T`:
    /// `faces[bf]` must come from `T`'s own field file
    /// (`crate::field_setup::faces_where` with
    /// `crate::field::BcKind::is_thermal_wall_function`), never derived from
    /// another field's.
    ///
    /// `wall` is the case's `kappa`/`E`/`C_mu` - SPEC-LIT S15.6, the SAME
    /// triple the momentum wall function reads, not a second copy a case
    /// could override independently by accident.
    ///
    /// Call once, after [`Self::new`] and before the first [`Self::correct`].
    /// A case with no `thermalWallFunction` patch on `T` never needs to call
    /// this at all - [`Self::correct`] skips the update entirely while
    /// [`Self::twd`] is `None`, and every field this module already set up
    /// (a plain fixed-T or fixed-flux wall, S26's original behaviour) is
    /// untouched.
    pub fn set_thermal_wall(&mut self, gpu: &Gpu, wall: WallFunctionCoeffs, faces: &[bool]) -> Result<()> {
        if faces.len() != self.m.n_boundary_faces {
            return Err(Error::Config(format!(
                "Energy::set_thermal_wall: {} face flags, the mesh has {} \
                 boundary faces",
                faces.len(),
                self.m.n_boundary_faces
            )));
        }
        self.check_not_interface(faces, "the Jayatilleke thermal wall function")?;
        self.wall = wall;
        self.twd = Some(ThermalWallData::build(gpu, faces)?);
        Ok(())
    }

    /// Wire SPEC-LIT §32.2's fixed wall heat flux onto whichever faces `T`'s
    /// OWN patch type named `fixedFluxTemperature` -
    /// `crate::field::BcKind::is_fixed_flux_temperature`, the same S15.5
    /// discipline [`Self::set_thermal_wall`] follows for
    /// `ThermalWallFunction`. Unlike that condition, this one needs no
    /// `WallFunctionCoeffs` at all - see `BcKind::FixedFluxTemperature`'s own
    /// doc for why `flux_to_grad` needs nothing but the current `k_eff_wall`.
    ///
    /// Call once, after [`Self::new`] and before the first [`Self::correct`].
    /// A case with no `fixedFluxTemperature` patch never needs to call this -
    /// [`Self::correct`] skips the update entirely while this list is empty.
    pub fn set_fixed_flux_walls(&mut self, gpu: &Gpu, faces: &[bool]) -> Result<()> {
        if faces.len() != self.m.n_boundary_faces {
            return Err(Error::Config(format!(
                "Energy::set_fixed_flux_walls: {} face flags, the mesh has {} \
                 boundary faces",
                faces.len(),
                self.m.n_boundary_faces
            )));
        }
        self.check_not_interface(faces, "SPEC-LIT 32.2's fixedFluxTemperature")?;
        let list: Vec<Label> = faces
            .iter()
            .enumerate()
            .filter(|(_, on)| **on)
            .map(|(bf, _)| bf as Label)
            .collect();
        self.ffq_n = list.len();
        // Same zero-length convention as `ThermalWallData::build`: a padded
        // one-element buffer that `update_fixed_flux` never reads, because it
        // returns early on `ffq_n == 0`.
        let padded = if list.is_empty() { vec![0 as Label] } else { list };
        self.ffq_faces = Some(gpu.upload(&padded)?);
        Ok(())
    }

    /// Wire SPEC-LIT 120.8's thermal family onto the faces and lumps
    /// [`crate::field_setup::thermal_walls`] reads from `T`'s OWN patch types
    /// - the same S15.5 discipline [`Self::set_fixed_flux_walls`] follows.
    /// The per-face `h`/`Ta`/`eps`/`R_l`/`q_in` go up as f64 buffers in BOTH
    /// builds, widened once, so the kernel never casts per iteration (SPEC-LIT
    /// 118.2).
    ///
    /// **Call this after [`Self::attach_conjugate`] and before the first
    /// [`Self::correct`]** - the interface check needs the conjugate mesh
    /// attached, exactly as the two setters above need it (SPEC-LIT 47.6: a
    /// face carries ONE condition).
    ///
    /// A `lumpedMassTemperature` lump is refused on a steady run (no `a_n`),
    /// and a lumped step is refused at [`Self::correct`] until
    /// [`Self::advance_lumped_masses`] has run for it. Empty walls store
    /// nothing and every later call is a no-op, like the two setters above.
    pub fn set_thermal_walls(&mut self, gpu: &Gpu, walls: &crate::cht::ambient::ThermalWalls) -> Result<()> {
        let nbf = self.m.n_boundary_faces;
        for f in &walls.faces {
            if f.bf >= nbf {
                return Err(Error::Config(format!(
                    "Energy::set_thermal_walls: face {} is not a boundary face of \
                     this mesh ({} faces) (SPEC-LIT 120.8)",
                    f.bf, nbf
                )));
            }
        }
        let mut flags = vec![false; nbf];
        for f in &walls.faces {
            flags[f.bf] = true;
        }
        self.check_not_interface(&flags, "SPEC-LIT 120.8's thermal walls")?;
        if !walls.lumps.is_empty() && self.ddt.scheme == DdtScheme::SteadyState {
            return Err(Error::Config(format!(
                "Energy::set_thermal_walls: `lumpedMassTemperature` needs the \
                 energy equation's own ddt row `a_n T^{{n+1}} + a_0 T^n + a_00 \
                 T^{{n-1}}` and this Energy is steady, so `a_n` is zero \
                 (SPEC-LIT 120.8)"
            )));
        }
        for l in &walls.lumps {
            let area: f64 = l.area.iter().sum();
            if l.faces.len() != l.area.len() || !(area > 0.0) || !area.is_finite() {
                return Err(Error::Config(format!(
                    "Energy::set_thermal_walls: `lumpedMassTemperature` on {} has {} \
                     faces and {} areas summing to {area} - the areas have to match \
                     the faces and sum to something finite and positive (SPEC-LIT \
                     120.8)",
                    l.patch,
                    l.faces.len(),
                    l.area.len()
                )));
            }
        }
        // A lump names its faces by boundary-face index; the per-step film
        // is written at that face's POSITION in the face list, mapped here
        // once. A lump face with no thermal face has nowhere to go.
        let mut position: Vec<Option<usize>> = vec![None; nbf];
        for (i, f) in walls.faces.iter().enumerate() {
            position[f.bf].get_or_insert(i);
        }
        let mut lump_positions: Vec<Vec<usize>> = Vec::with_capacity(walls.lumps.len());
        for l in &walls.lumps {
            let mut at = Vec::with_capacity(l.faces.len());
            for &bf in &l.faces {
                match position.get(bf).copied().flatten() {
                    Some(i) => at.push(i),
                    None => {
                        return Err(Error::Config(format!(
                            "Energy::set_thermal_walls: `lumpedMassTemperature` on {} \
                             names boundary face {bf}, which is not a thermal face of \
                             this set - each of a lump's faces must also be one of the \
                             set's faces (SPEC-LIT 120.8)",
                            l.patch
                        )));
                    }
                }
            }
            lump_positions.push(at);
        }
        if walls.faces.is_empty() && walls.lumps.is_empty() {
            return Ok(());
        }

        let face: Vec<Label> = walls.faces.iter().map(|f| f.bf as Label).collect();
        let h: Vec<f64> = walls.faces.iter().map(|f| f.h).collect();
        let t_inf: Vec<f64> = walls.faces.iter().map(|f| f.t_inf).collect();
        let eps: Vec<f64> = walls.faces.iter().map(|f| f.emissivity).collect();
        let r_layers: Vec<f64> = walls.faces.iter().map(|f| f.r_layers).collect();
        let q_in: Vec<f64> = walls.faces.iter().map(|f| f.q_in).collect();
        let advective: Vec<Label> =
            walls.faces.iter().map(|f| Label::from(f.advective)).collect();
        let n = face.len();
        self.thermal = Some(DeviceThermalWalls {
            face: gpu.upload(&face)?,
            face_host_list: face,
            h: gpu.upload(&h)?,
            t_inf: gpu.upload(&t_inf)?,
            eps: gpu.upload(&eps)?,
            r_layers: gpu.upload(&r_layers)?,
            q_in: gpu.upload(&q_in)?,
            advective: gpu.upload(&advective)?,
            n,
            h_host: h,
            t_inf_host: t_inf,
        });
        self.thermal_lumps = walls
            .lumps
            .iter()
            .zip(lump_positions)
            .map(|(l, faces)| ThermalLump {
                mass_cp: l.mass_cp,
                area: l.area.iter().sum(),
                t0: l.t0,
                t_n: 0.0,
                t_nm1: 0.0,
                started: false,
                faces,
                areas: l.area.clone(),
            })
            .collect();
        self.lumps_ready = false;
        Ok(())
    }

    /// SPEC-LIT 120.8: rewrite every thermal face's `(fr, refValue, refGrad)`
    /// by [`crate::cht::ambient::ThermalFace::triple`] from the CURRENT conductance -
    /// a no-op without faces. Reads `self.k_eff_face.bf`, so it MUST run
    /// after [`Self::update_k_eff`]; and it reads `self.phi_conv.bf`, so the
    /// [`Self::correct`] launch runs right after [`Self::update_conv_flux`],
    /// which is what makes (120.8h) read the flux it is assembled with. Both
    /// launches sit inside the captured region of
    /// `the_energy_correction_replays_bitwise`.
    pub fn refresh_thermal_walls(&mut self, gpu: &Gpu) -> Result<()> {
        let Some(tw) = &self.thermal else {
            return Ok(());
        };
        if tw.n == 0 {
            return Ok(());
        }
        let sigma = crate::radiation::SIGMA_SB as f64;
        let Self { ek, t, m, k_eff_face, phi_conv, thermal, .. } = self;
        let tw = thermal.as_ref().expect("checked above");
        ek.thermal_wall(
            gpu,
            &mut t.fr,
            &mut t.ref_value,
            &mut t.ref_grad,
            &t.bf,
            &t.f,
            &m.b_face_cells,
            &k_eff_face.bf,
            &m.b_delta_coeffs,
            &phi_conv.bf,
            &m.b_mag_sf,
            &tw.face,
            &tw.h,
            &tw.t_inf,
            &tw.eps,
            &tw.r_layers,
            &tw.q_in,
            &tw.advective,
            sigma,
            tw.n,
        )
    }

    /// SPEC-LIT 120.8's ONE host round trip per time step: record each
    /// lump's `T_m` by (120.8g) - the CURRENT area mean of `T_b` - rotate
    /// its two f64 levels, and upload the step's area-shared `H` and
    /// `T_ref` onto the lump's faces' mirrors. Call it once per transient
    /// step, after the step is opened and before its first [`Self::correct`]
    /// - never once per outer corrector. A no-op without lumps.
    pub fn advance_lumped_masses(&mut self, gpu: &Gpu) -> Result<()> {
        if self.thermal_lumps.is_empty() {
            return Ok(());
        }
        // The energy equation's OWN ddt row, exactly as `add_ddt` assembles
        // it - Euler, or `backward` from its Euler first step (SPEC-LIT
        // 105.16-105.17).
        let c = self.ddt.state.coeffs(self.ddt.scheme)?;
        let (a_n, a_0, a_00) = (c.a_n as f64, c.a_0 as f64, c.a_00 as f64);
        if a_n == 0.0 {
            return Err(Error::Config(format!(
                "Energy::advance_lumped_masses: the ddt row's `a_n` is zero, so \
                 (120.8g)'s `H = m cp a_n / A` has nothing to divide by - a \
                 `lumpedMassTemperature` patch needs a transient step (SPEC-LIT \
                 120.8)"
            )));
        }
        // (120.8g) reads the faces the PREVIOUS solve left; one download for
        // every lump, and none at all before the first step has solved.
        let bf_values: Vec<Scalar> = if self.thermal_lumps.iter().any(|l| l.started) {
            gpu.download(&self.t.bf)?
        } else {
            Vec::new()
        };
        let Some(tw) = &mut self.thermal else {
            return Err(Error::Config(
                "Energy::advance_lumped_masses: lumps are wired but no thermal \
                 faces were set (SPEC-LIT 120.8)"
                    .to_string(),
            ));
        };
        for lump in &mut self.thermal_lumps {
            if lump.started {
                let (mut sa, mut sb) = (0.0f64, 0.0f64);
                for (k, &fi) in lump.faces.iter().enumerate() {
                    let bf = tw.face_host(fi);
                    sa += lump.areas[k];
                    sb += lump.areas[k] * (bf_values[bf] as f64);
                }
                let t_new = sb / sa;
                lump.t_nm1 = lump.t_n;
                lump.t_n = t_new;
            } else {
                lump.started = true;
                lump.t_n = lump.t0;
                lump.t_nm1 = lump.t0;
            }
            let (h, t_ref) = crate::cht::ambient::lump_coefficients(
                lump.mass_cp,
                lump.area,
                a_n,
                a_0,
                a_00,
                lump.t_n,
                lump.t_nm1,
            );
            for &fi in &lump.faces {
                tw.h_host[fi] = h;
                tw.t_inf_host[fi] = t_ref;
            }
        }
        gpu.write(&mut tw.h, &tw.h_host)?;
        gpu.write(&mut tw.t_inf, &tw.t_inf_host)?;
        self.lumps_ready = true;
        Ok(())
    }

    /// Each lump's CURRENT area mean of `T_b` - (120.8g)'s right-hand side,
    /// as the faces stand this instant. Between corrections.
    pub fn lumped_mass_temperatures(&self, gpu: &Gpu) -> Result<Vec<f64>> {
        if self.thermal_lumps.is_empty() {
            return Ok(Vec::new());
        }
        let Some(tw) = &self.thermal else {
            return Err(Error::Config(
                "Energy::lumped_mass_temperatures: lumps are wired but no thermal \
                 faces were set (SPEC-LIT 120.8)"
                    .to_string(),
            ));
        };
        let bf_values = gpu.download(&self.t.bf)?;
        Ok(self
            .thermal_lumps
            .iter()
            .map(|l| {
                let (mut sa, mut sb) = (0.0f64, 0.0f64);
                for (k, &fi) in l.faces.iter().enumerate() {
                    let bf = tw.face_host(fi);
                    sa += l.areas[k];
                    sb += l.areas[k] * (bf_values[bf] as f64);
                }
                sb / sa
            })
            .collect())
    }

    /// Advance the ddt scheme's own time-step bookkeeping - call ONCE per
    /// transient time step from the SECOND step on (SPEC-LIT 105.17), next to
    /// [`Self::advance_time_levels`], [`GasState::advance_time_levels`] and
    /// [`field_ops::advance_time_levels`] on `T` itself - never once per
    /// outer corrector.
    pub fn advance_time_step(&mut self, next_dt: Scalar) {
        self.ddt.advance(next_dt);
    }

    /// Rotate `T`'s time levels: `f00 <- f0 <- f`, in that order - SPEC-LIT
    /// 105.17. Call ONCE per transient time step from the SECOND step on,
    /// BEFORE [`GasState::update_density`], next to [`Self::advance_time_step`]
    /// and [`GasState::advance_time_levels`] - never once per outer corrector.
    pub fn advance_time_levels(&mut self, gpu: &Gpu) -> Result<()> {
        field_ops::advance_time_levels(gpu, &self.fldk, &mut self.t)
    }

    // ---- §59 the conjugate retarget --------------------------------------

    /// Retarget this equation at SPEC-LIT §47.4's concatenated fluid+solid
    /// thermal mesh - SPEC-LIT §59, and the piece §47.14 deferred.
    ///
    /// The `GpuMesh` this [`Energy`] was built on must already BE the thermal
    /// mesh: this call adds the blend operands (S59.3), not the mesh. `cond`
    /// is [`crate::cht::Conduction`] built over that same mesh, whose solid
    /// half supplies `Dhat/Delta`, `Dhat/|Sf|` and `rho_s c_s`; its fluid half
    /// is computed and then masked away, because on a fluid face the
    /// coefficient is the LIVE `k_eff` and not a static one (S59.5).
    ///
    /// **Call this before [`Self::set_thermal_wall`] and
    /// [`Self::set_fixed_flux_walls`].** §47.6 says a face carries one
    /// condition, and the two setters check their faces against this mesh's
    /// interface faces; calling them first would leave nothing to check
    /// against, so this function refuses that order by name rather than
    /// letting a face quietly end up with two conditions.
    ///
    /// Until this is called the `cht` field is `None` and this file behaves
    /// exactly as §26 left it - SPEC-LIT §59.5's first claim, and the reason
    /// the retarget is a method rather than a constructor argument.
    pub fn attach_conjugate(
        &mut self,
        gpu: &Gpu,
        tm: &ThermalMesh,
        cond: &Conduction,
    ) -> Result<()> {
        let m = self.m;
        let h = &tm.host;
        if h.n_cells != m.n_cells
            || h.n_internal_faces != m.n_internal_faces
            || h.n_boundary_faces != m.n_boundary_faces
        {
            return Err(Error::Config(format!(
                "Energy::attach_conjugate: this Energy was built on a mesh with \
                 ({}, {}, {}) cells/internal faces/boundary faces and the thermal \
                 mesh has ({}, {}, {}). The Energy must be constructed on the \
                 CONCATENATED mesh itself (SPEC-LIT 47.4), not on the fluid one",
                m.n_cells,
                m.n_internal_faces,
                m.n_boundary_faces,
                h.n_cells,
                h.n_internal_faces,
                h.n_boundary_faces
            )));
        }
        match tm.regions.first() {
            Some(r) if r.kind == RegionKind::Fluid => {}
            Some(r) => {
                return Err(Error::Config(format!(
                    "Energy::attach_conjugate: region 0 is '{}', a SOLID region. \
                     This equation is the fluid half of SPEC-LIT 47's coupling and \
                     needs the fluid block first (SPEC-LIT 47.4's numbering \
                     invariant). A stack with no fluid in it is what \
                     `crate::cht::ConjugateHeat` solves, and it needs no Energy at \
                     all",
                    r.name
                )))
            }
            None => {
                return Err(Error::Config(
                    "Energy::attach_conjugate: the thermal mesh has no regions"
                        .to_string(),
                ))
            }
        }
        if self.twd.is_some() || self.ffq_faces.is_some() {
            return Err(Error::Config(
                "Energy::attach_conjugate: set_thermal_wall / \
                 set_fixed_flux_walls was called first. SPEC-LIT 47.6: a face \
                 carries ONE condition, and the check that no face is both a wall \
                 function (or a fixed-flux wall) and a conjugate interface can \
                 only run if the interface is attached first. Attach, then set the \
                 walls"
                    .to_string(),
            ));
        }

        let n = h.n_cells;
        let nif = h.n_internal_faces;
        let nbf = h.n_boundary_faces;

        // A cell's region, and from it the two masks. Exactly 1.0 and exactly
        // 0.0 - (S59.3)'s "the blend is bitwise the identity on the side it
        // keeps" is a statement about these being exact.
        let mut is_fluid_cell = vec![false; n];
        for block in &tm.regions {
            if block.kind == RegionKind::Fluid {
                for c in block.cells() {
                    is_fluid_cell[c] = true;
                }
            }
        }

        let cell_fluid: Vec<Scalar> = is_fluid_cell
            .iter()
            .map(|f| if *f { 1.0 } else { 0.0 })
            .collect();
        let solid_rho_c: Vec<Scalar> = (0..n)
            .map(|c| if is_fluid_cell[c] { 0.0 } else { cond.rho_c[c] })
            .collect();

        // An internal face lies wholly inside one region: the regions are
        // separate blocks and the interface is a BOUNDARY face on each side
        // (SPEC-LIT 47.4). That is an invariant worth checking rather than
        // assuming, because if it ever broke the mask would be silently
        // half-right.
        let mut face_fluid = vec![0.0 as Scalar; nif];
        for f in 0..nif {
            let o = h.owner[f] as usize;
            let nb = h.neighbour[f] as usize;
            if is_fluid_cell[o] != is_fluid_cell[nb] {
                return Err(Error::Mesh(format!(
                    "Energy::attach_conjugate: internal face {f} joins cell {o} \
                     (fluid = {}) to cell {nb} (fluid = {}). A fluid/solid \
                     INTERNAL face cannot exist - SPEC-LIT 47.4 concatenates the \
                     regions as separate blocks and couples them through paired \
                     BOUNDARY faces",
                    is_fluid_cell[o], is_fluid_cell[nb]
                )));
            }
            face_fluid[f] = if is_fluid_cell[o] { 1.0 } else { 0.0 };
        }

        let mut b_face_fluid = vec![0.0 as Scalar; nbf];
        for bf in 0..nbf {
            let c = h.b_face_cells[bf] as usize;
            b_face_fluid[bf] = if is_fluid_cell[c] { 1.0 } else { 0.0 };
        }
        let interface_face = tm.interface_faces();
        let b_face_conv: Vec<Scalar> = (0..nbf)
            .map(|bf| if interface_face[bf] { 0.0 } else { b_face_fluid[bf] })
            .collect();

        let solid_gamma: Vec<Scalar> = (0..nif)
            .map(|f| if face_fluid[f] > 0.0 { 0.0 } else { cond.gamma_mag_sf[f] })
            .collect();
        let b_solid_gamma: Vec<Scalar> = (0..nbf)
            .map(|bf| {
                if b_face_fluid[bf] > 0.0 {
                    0.0
                } else {
                    cond.b_gamma_mag_sf[bf]
                }
            })
            .collect();
        let b_solid_cond: Vec<Scalar> = (0..nbf)
            .map(|bf| {
                if b_face_fluid[bf] > 0.0 {
                    0.0
                } else {
                    cond.b_conductance[bf]
                }
            })
            .collect();

        self.cht = Some(ConjugateEnergy {
            cell_fluid: gpu.upload(&cell_fluid)?,
            solid_rho_c: gpu.upload(&solid_rho_c)?,
            face_fluid: gpu.upload(&face_fluid)?,
            b_face_fluid: gpu.upload(&b_face_fluid)?,
            b_face_conv: gpu.upload(&b_face_conv)?,
            solid_gamma: gpu.upload(&solid_gamma)?,
            b_solid_gamma: gpu.upload(&b_solid_gamma)?,
            b_solid_cond: gpu.upload(&b_solid_cond)?,
            b_cond: gpu.zeros(nbf.max(1))?,
            interfaces: ConjugateInterfaces::new(gpu, tm)?,
            n_fluid_cells: tm.regions[0].n_cells,
            n_fluid_boundary_faces: tm.regions[0].n_boundary_faces,
            interface_face,
        });
        Ok(())
    }

    /// SPEC-LIT §59's retarget, or `None` on the single-region path.
    pub fn conjugate(&self) -> Option<&ConjugateEnergy> {
        self.cht.as_ref()
    }

    pub fn conjugate_mut(&mut self) -> Option<&mut ConjugateEnergy> {
        self.cht.as_mut()
    }

    /// The interface heat balance - SPEC-LIT §47.12 Gate 4, with a fluid on
    /// one side. Zero when nothing is attached.
    pub fn interface_flux(&mut self, gpu: &Gpu) -> Result<InterfaceFlux> {
        let m = self.m;
        let Self { cht, t, .. } = self;
        let Some(cht) = cht.as_mut() else {
            return Ok(InterfaceFlux::default());
        };
        let ConjugateEnergy { interfaces, b_cond, .. } = cht;
        interfaces.flux(gpu, t, m, b_cond)
    }

    /// SPEC-LIT §59.6: refuse a face that would carry two conditions.
    fn check_not_interface(&self, faces: &[bool], what: &str) -> Result<()> {
        let Some(cht) = &self.cht else { return Ok(()) };
        for (bf, on) in faces.iter().enumerate() {
            if *on && cht.is_interface_face(bf) {
                return Err(Error::Config(format!(
                    "boundary face {bf} is a conjugate interface face AND asks for \
                     {what}. SPEC-LIT 47.6: the two rewrite the same (fr, refValue, \
                     refGrad) triple on the same face, so a face carries ONE of \
                     them. Put `coupledTemperature` on the interface and the other \
                     condition somewhere else"
                )));
            }
        }
        Ok(())
    }

    /// (S59.3)'s first blend: `rho_cp := rho_cp * m_cell + rho_s c_s`, on all
    /// three time levels. A no-op while nothing is attached.
    fn blend_rho_cp(&mut self, gpu: &Gpu) -> Result<()> {
        let n = self.m.n_cells;
        let Self { cht, fldk, rho_cp, rho_cp0, rho_cp00, .. } = self;
        let Some(cht) = cht.as_ref() else { return Ok(()) };
        for level in [rho_cp, rho_cp0, rho_cp00] {
            field_ops::multiply_field(gpu, fldk, level, &cht.cell_fluid, n)?;
            field_ops::add_field(gpu, fldk, level, &cht.solid_rho_c, n)?;
        }
        Ok(())
    }

    /// (S59.3)'s second blend and (S59.5)'s conductance, both off the `k_eff`
    /// [`Self::update_k_eff`] has just written. A no-op while nothing is
    /// attached.
    fn blend_k_eff(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        let (nif, nbf) = (m.n_internal_faces, m.n_boundary_faces);
        let Self { cht, fldk, k_eff_mag_sf, k_eff_face, .. } = self;
        let Some(cht) = cht.as_mut() else { return Ok(()) };

        field_ops::multiply_field(gpu, fldk, &mut k_eff_mag_sf.f, &cht.face_fluid, nif)?;
        field_ops::add_field(gpu, fldk, &mut k_eff_mag_sf.f, &cht.solid_gamma, nif)?;
        field_ops::multiply_field(gpu, fldk, &mut k_eff_mag_sf.bf, &cht.b_face_fluid, nbf)?;
        field_ops::add_field(gpu, fldk, &mut k_eff_mag_sf.bf, &cht.b_solid_gamma, nbf)?;

        // C_b = k_eff,b Delta_b on a fluid face, Dhat_b/|Sf| on a solid one -
        // (S59.5). Rebuilt from scratch every call, so it carries no lag and
        // cannot accumulate.
        field_ops::copy_field(gpu, fldk, &mut cht.b_cond, &k_eff_face.bf, nbf)?;
        field_ops::multiply_field(gpu, fldk, &mut cht.b_cond, &m.b_delta_coeffs, nbf)?;
        field_ops::multiply_field(gpu, fldk, &mut cht.b_cond, &cht.b_face_fluid, nbf)?;
        field_ops::add_field(gpu, fldk, &mut cht.b_cond, &cht.b_solid_cond, nbf)
    }

    /// §47.2's triple on both sides, and (S47.9)'s coefficient override
    /// written straight into `k_eff_mag_sf.bf` - which [`Self::update_k_eff`]
    /// rebuilds from scratch every call, so the override cannot compound
    /// (SPEC-LIT §59.3). A no-op while nothing is attached.
    fn update_conjugate_interface(&mut self, gpu: &Gpu) -> Result<()> {
        if self.cht.is_none() {
            return Ok(());
        }
        let m = self.m;
        {
            let Self { cht, t, k_eff_mag_sf, .. } = self;
            let Some(cht) = cht.as_ref() else { return Ok(()) };
            cht.interfaces
                .update(gpu, t, m, &cht.b_cond, &mut k_eff_mag_sf.bf)?;
        }
        field_ops::correct_boundary_conditions(gpu, &self.fldk, &mut self.t, m)
    }

    /// (S59.3)'s mask on the convected flux - the one line that makes
    /// SPEC-LIT §59.2's "the convective term vanishes in the solid in every
    /// bit" a property of THIS equation rather than of whatever driver built
    /// `phi`. A no-op while nothing is attached.
    fn mask_conv_flux(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        let Self { cht, fldk, phi_conv, .. } = self;
        let Some(cht) = cht.as_ref() else { return Ok(()) };
        field_ops::multiply_field(gpu, fldk, &mut phi_conv.f, &cht.face_fluid, m.n_internal_faces)?;
        field_ops::multiply_field(gpu, fldk, &mut phi_conv.bf, &cht.b_face_conv, m.n_boundary_faces)
    }

    /// (S59.3)'s mask on `dp0/dt`: a solid does not have a thermodynamic
    /// pressure, so §25.2's term is exactly zero there. A no-op while nothing
    /// is attached.
    fn mask_dp0dt(&mut self, gpu: &Gpu) -> Result<()> {
        let n = self.m.n_cells;
        let Self { cht, fldk, dp0dt_su, .. } = self;
        let Some(cht) = cht.as_ref() else { return Ok(()) };
        field_ops::multiply_field(gpu, fldk, dp0dt_su, &cht.cell_fluid, n)
    }

    /// Evaluate the boundary faces and seed both old time levels from the
    /// initial field - call once, before the first [`GasState::update_density`].
    pub fn initialise(&mut self, gpu: &Gpu) -> Result<()> {
        // SPEC-LIT 139.5: the part's halo + boundary evaluation when an
        // exchange is set, the rank-local call otherwise.
        match self.exchange.as_deref_mut() {
            Some(x) => x.field(gpu, &self.fldk, &mut self.t, self.m)?,
            None => {
                field_ops::correct_boundary_conditions(gpu, &self.fldk, &mut self.t, self.m)?
            }
        }
        field_ops::seed_old_time(gpu, &self.fldk, &mut self.t)
    }

    // ---- assembly pieces -----------------------------------------------

    /// Refresh the three `rho cp` levels. Under `backward` they are SPEC-LIT
    /// 105.17's `rho* cp = cp p0 / (R_s T*)` on all three levels, with
    /// `T* = 2 T^{n-1} - T^{n-2}` cell by cell and `p0` the current
    /// thermodynamic pressure - the non-conservative `rho* cp ddt(T)`, because
    /// the conservative BDF2 row cannot be second order here: one outer
    /// corrector has run, so `rho^n` is `rho(T^{n-1})`, and with it the row
    /// collapses to `(3/2)(p0/R_s)(T^n/T^{n-1} - 1)/dt`. Any other scheme runs
    /// the launches it always ran, `gas.rho()` level by level.
    fn refresh_rho_cp(&mut self, gpu: &Gpu, gas: &GasState) -> Result<()> {
        let n = self.m.n_cells;
        let cp = self.props.cp;

        if self.ddt.scheme == DdtScheme::Backward {
            let rs = gas.props().r_s();
            field_ops::copy_field(gpu, &self.fldk, &mut self.t_star, &self.t.f00, n)?;
            field_ops::scale_field(gpu, &self.fldk, &mut self.t_star, -1.0, n)?;
            field_ops::add_field(gpu, &self.fldk, &mut self.t_star, &self.t.f0, n)?;
            field_ops::add_field(gpu, &self.fldk, &mut self.t_star, &self.t.f0, n)?;
            for level in [&mut self.rho_cp, &mut self.rho_cp0, &mut self.rho_cp00] {
                // (133.20) at T*: `(p0/R) cp / ((1/W) T*)`, the current level's
                // 1/W, as (133.13) takes the cp field as last set.
                if let Some(iw) = gas.mixture_inv_w_scalar() {
                    field_ops::set_field(gpu, &self.fldk, level, number(Slot::P0PerR, 0, gas.p0() / gas.props().r_universal), n)?;
                    field_ops::divide_field(gpu, &self.fldk, level, iw, n)?;
                    match &self.cp_field {
                        None => field_ops::scale_field(gpu, &self.fldk, level, cp, n)?,
                        Some(f) => field_ops::multiply_field(gpu, &self.fldk, level, &f.cp.f, n)?,
                    }
                    field_ops::divide_field(gpu, &self.fldk, level, &self.t_star, n)?;
                    continue;
                }
                match &self.cp_field {
                    None => field_ops::set_field(gpu, &self.fldk, level, number(Slot::CpP0PerRs, 0, cp * gas.p0() / rs), n)?,
                    // (133.13) under backward: `(p0/R_s) cp_c / T*_c`.
                    Some(f) => {
                        field_ops::set_field(gpu, &self.fldk, level, number(Slot::P0PerRs, 0, gas.p0() / rs), n)?;
                        field_ops::multiply_field(gpu, &self.fldk, level, &f.cp.f, n)?;
                    }
                }
                field_ops::divide_field(gpu, &self.fldk, level, &self.t_star, n)?;
            }
            return self.blend_rho_cp(gpu);
        }

        // (133.13): `rho_c cp_c` on all three levels, the field as last set.
        if let Some(f) = &self.cp_field {
            for (level, rho) in [
                (&mut self.rho_cp, &gas.rho().f),
                (&mut self.rho_cp0, &gas.rho().f0),
                (&mut self.rho_cp00, &gas.rho().f00),
            ] {
                field_ops::copy_field(gpu, &self.fldk, level, rho, n)?;
                field_ops::multiply_field(gpu, &self.fldk, level, &f.cp.f, n)?;
            }
            return self.blend_rho_cp(gpu);
        }

        field_ops::copy_field(gpu, &self.fldk, &mut self.rho_cp, &gas.rho().f, n)?;
        field_ops::scale_field(gpu, &self.fldk, &mut self.rho_cp, cp, n)?;

        field_ops::copy_field(gpu, &self.fldk, &mut self.rho_cp0, &gas.rho().f0, n)?;
        field_ops::scale_field(gpu, &self.fldk, &mut self.rho_cp0, cp, n)?;

        field_ops::copy_field(gpu, &self.fldk, &mut self.rho_cp00, &gas.rho().f00, n)?;
        field_ops::scale_field(gpu, &self.fldk, &mut self.rho_cp00, cp, n)?;

        // SPEC-LIT (S59.3), and a no-op on the single-region path.
        self.blend_rho_cp(gpu)
    }

    /// `k_eff` on every face (S26), from the CURRENT `gas.rho()` interpolated
    /// to faces by linear interpolation (S25.3's DESIGN note: "rho_f by
    /// linear interpolation of cell rho" - the same convention this crate
    /// already uses for every other face diffusivity).
    fn update_k_eff(
        &mut self,
        gpu: &Gpu,
        nut: &GpuScalarField,
        gas: &GasState,
        nu: Scalar,
    ) -> Result<()> {
        let m = self.m;
        fv::interpolate_linear(gpu, &self.fvk, &mut self.rho_face, gas.rho(), m)?;
        fv::interpolate_linear(gpu, &self.fvk, &mut self.nut_face, nut, m)?;

        // SPEC-LIT S37.3. The two branches differ in nothing but where `Pr_t`
        // comes from: one number divided into `cp` once on the host, or one
        // evaluation of the correlation per face on the device. `Constant` is
        // the default and is bit-for-bit the pass this module has always run.
        match self.props.pr_t_model {
            PrtModel::Constant => {
                let cp_over_prt = self.props.cp / self.props.pr_t;
                // SPEC-LIT §100.10: with a curve the molecular part is added
                // per face below, so the kernel's constant is zero.
                let k_mol = if self.k_curve.is_some() { 0.0 } else { self.props.k };
                self.ek.k_eff(
                    gpu,
                    &mut self.k_eff_face.f,
                    &self.rho_face.f,
                    &self.nut_face.f,
                    k_mol,
                    cp_over_prt,
                    m.n_internal_faces,
                )?;
                self.ek.k_eff(
                    gpu,
                    &mut self.k_eff_face.bf,
                    &self.rho_face.bf,
                    &self.nut_face.bf,
                    k_mol,
                    cp_over_prt,
                    m.n_boundary_faces,
                )?;

                if let Some(kc) = &mut self.k_curve {
                    kc.dev.evaluate(gpu, &kc.kern, &mut kc.k.f, &self.t.f, kc.n_cells)?;
                    kc.dev.evaluate(gpu, &kc.kern, &mut kc.k.bf, &self.t.bf, kc.n_bf)?;
                    fv::interpolate_linear(gpu, &self.fvk, &mut kc.k_face, &kc.k, m)?;
                    field_ops::add_field(gpu, &self.fldk, &mut self.k_eff_face.f, &kc.k_face.f, m.n_internal_faces)?;
                    field_ops::add_field(gpu, &self.fldk, &mut self.k_eff_face.bf, &kc.k_face.bf, m.n_boundary_faces)?;
                }
            }
            PrtModel::KaysCrawford => {
                self.ek.k_eff_kays_crawford(
                    gpu,
                    &mut self.k_eff_face.f,
                    &self.rho_face.f,
                    &self.nut_face.f,
                    self.props.k,
                    self.props.cp,
                    nu,
                    self.props.pr,
                    self.props.pr_t,
                    m.n_internal_faces,
                )?;
                self.ek.k_eff_kays_crawford(
                    gpu,
                    &mut self.k_eff_face.bf,
                    &self.rho_face.bf,
                    &self.nut_face.bf,
                    self.props.k,
                    self.props.cp,
                    nu,
                    self.props.pr,
                    self.props.pr_t,
                    m.n_boundary_faces,
                )?;
            }
        }

        field_ops::copy_field(gpu, &self.fldk, &mut self.k_eff_mag_sf.f, &self.k_eff_face.f, m.n_internal_faces)?;
        field_ops::multiply_field(gpu, &self.fldk, &mut self.k_eff_mag_sf.f, &m.mag_sf, m.n_internal_faces)?;

        field_ops::copy_field(gpu, &self.fldk, &mut self.k_eff_mag_sf.bf, &self.k_eff_face.bf, m.n_boundary_faces)?;
        field_ops::multiply_field(gpu, &self.fldk, &mut self.k_eff_mag_sf.bf, &m.b_mag_sf, m.n_boundary_faces)?;

        // SPEC-LIT (S59.3)/(S59.5), and a no-op on the single-region path.
        self.blend_k_eff(gpu)
    }

    /// SPEC-LIT S29.3: rewrite `T`'s Robin triple on every
    /// `thermalWallFunction` face - a no-op while [`Self::twd`] is `None`
    /// (`set_thermal_wall` was never called). Reads `self.k_eff_face.bf`, so
    /// it MUST run after [`Self::update_k_eff`] and before
    /// [`Self::assemble`]; `k` is the turbulence kinetic energy's cell field
    /// and `rho` its density, both at the SAME lag `nut` itself carries into
    /// this equation - the standard segregated coupling every other
    /// coefficient here already runs at.
    ///
    /// `k_min` is [`crate::io::case::TurbulenceControls::k_min`]'s own
    /// default (`1e-15`) rather than a case override reaching in here: unlike
    /// `kappa`/`E`/`C_mu` (SPEC-LIT S15.6), it is a floor against `sqrt(0)`,
    /// not a physical constant the model and the wall treatment could
    /// disagree about.
    fn update_thermal_wall(&mut self, gpu: &Gpu, k: &DevBuf<Scalar>, rho: &DevBuf<Scalar>, nu: Scalar) -> Result<()> {
        const K_MIN: Scalar = 1e-15;

        let Some(twd) = &self.twd else {
            return Ok(());
        };

        twd.update(
            gpu,
            &mut self.t.fr,
            &mut self.t.ref_grad,
            &self.t.ref_value,
            &self.t.f,
            k,
            rho,
            &self.k_eff_face.bf,
            self.m,
            &self.wall,
            nu,
            self.props.cp,
            self.props.pr,
            self.props.pr_t,
            K_MIN,
        )
    }

    /// SPEC-LIT §32.2: rewrite `T`'s Robin triple on every
    /// `fixedFluxTemperature` face to `ref_grad = q/k_eff_wall` with the
    /// CURRENT `k_eff_wall` - a no-op while [`Self::ffq_faces`] is `None`
    /// (`set_fixed_flux_walls` was never called). Reads `self.k_eff_face.bf`,
    /// so it MUST run after [`Self::update_k_eff`] and before
    /// [`Self::assemble`], exactly like [`Self::update_thermal_wall`].
    fn update_fixed_flux(&mut self, gpu: &Gpu) -> Result<()> {
        let Some(face) = &self.ffq_faces else {
            return Ok(());
        };
        self.ek.fixed_flux(
            gpu,
            &mut self.t.fr,
            &mut self.t.ref_grad,
            &self.t.ref_value,
            &self.k_eff_face.bf,
            face,
            self.ffq_n,
        )
    }

    /// `phi_conv = cp * rho_f * phi` - S26's mass flux, reusing the
    /// `rho_face` [`Self::update_k_eff`] just built (call that one first).
    fn update_conv_flux(&mut self, gpu: &Gpu, phi: &GpuSurfaceScalarField) -> Result<()> {
        let m = self.m;
        let cp = self.props.cp;

        // (133.14): `phi_m,f = cp_f rho_f phi_f`, `cp_f` interpolated once
        // when the field was set.
        if let Some(f) = &self.cp_field {
            let (nif, nbf) = (m.n_internal_faces, m.n_boundary_faces);
            field_ops::copy_field(gpu, &self.fldk, &mut self.phi_conv.f, &phi.f, nif)?;
            field_ops::multiply_field(gpu, &self.fldk, &mut self.phi_conv.f, &self.rho_face.f, nif)?;
            field_ops::multiply_field(gpu, &self.fldk, &mut self.phi_conv.f, &f.cp_face.f, nif)?;
            field_ops::copy_field(gpu, &self.fldk, &mut self.phi_conv.bf, &phi.bf, nbf)?;
            field_ops::multiply_field(gpu, &self.fldk, &mut self.phi_conv.bf, &self.rho_face.bf, nbf)?;
            field_ops::multiply_field(gpu, &self.fldk, &mut self.phi_conv.bf, &f.cp_face.bf, nbf)?;
            return self.mask_conv_flux(gpu);
        }

        field_ops::copy_field(gpu, &self.fldk, &mut self.phi_conv.f, &phi.f, m.n_internal_faces)?;
        field_ops::multiply_field(gpu, &self.fldk, &mut self.phi_conv.f, &self.rho_face.f, m.n_internal_faces)?;
        field_ops::scale_field(gpu, &self.fldk, &mut self.phi_conv.f, cp, m.n_internal_faces)?;

        field_ops::copy_field(gpu, &self.fldk, &mut self.phi_conv.bf, &phi.bf, m.n_boundary_faces)?;
        field_ops::multiply_field(gpu, &self.fldk, &mut self.phi_conv.bf, &self.rho_face.bf, m.n_boundary_faces)?;
        field_ops::scale_field(gpu, &self.fldk, &mut self.phi_conv.bf, cp, m.n_boundary_faces)?;

        // SPEC-LIT (S59.3)'s mask, and SPEC-LIT §59.2's whole guarantee: on a
        // solid or interface face `phi_conv` becomes an exact +-0.0, and every
        // convection kernel's contribution is a PRODUCT with it, so the solid
        // block of the matrix is §46's conduction matrix in every bit. A no-op
        // on the single-region path.
        self.mask_conv_flux(gpu)
    }

    fn add_ddt(&mut self, gpu: &Gpu) -> Result<()> {
        if !self.ddt.is_active() {
            return Ok(());
        }
        match self.ddt.scheme {
            DdtScheme::SteadyState => Ok(()),
            DdtScheme::Euler | DdtScheme::Backward => {
                let c = self.ddt.state.coeffs(self.ddt.scheme)?;
                crate::timescheme::fvm_ddt_rho(
                    gpu,
                    &self.tsk,
                    &mut self.a,
                    self.m,
                    &self.rho_cp,
                    &self.rho_cp0,
                    &self.rho_cp00,
                    &self.t.f0,
                    &self.t.f00,
                    c,
                    1.0,
                )
            }
            other => Err(Error::Config(format!(
                "energy: ddt scheme {other:?} reached assembly unreconciled \
                 - Energy::new is supposed to reject this before it gets here"
            ))),
        }
    }

    /// Assemble the matrix once (one non-orthogonal pass). SPEC-LIT S26's
    /// terms, in the order they are added:
    ///
    /// 1. `ddt(rho cp, T)` - rho*cp-weighted, whichever of Euler/backward
    ///    `ddtSchemes` named ([`Self::add_ddt`]).
    /// 2. `div(phi_m, T)` - Gauss convection on the mass flux.
    /// 3. the bounded correction, UNCONDITIONALLY - but as S3.1
    ///    STABILISATION of the discrete continuity residual, not as S26's
    ///    `-T div(u)` physics, which on the mass flux it is not (S26.1).
    /// 4. the scheme's own deferred correction, if it has one.
    /// 5. `laplacian(k_eff, T)`, plus its non-orthogonal correction if the
    ///    case asked for one.
    /// 6. the S18 registry (`fvm_su`/`fvm_sp`) and `dp0/dt`, both explicit.
    fn assemble(&mut self, gpu: &Gpu, gas: &GasState) -> Result<()> {
        self.assemble_prefix(gpu, gas, AssemblyStage::All)
    }

    /// [`Self::assemble`], stopped after `stage`.
    ///
    /// The solver only ever calls this with [`AssemblyStage::All`], which is
    /// every line below in the order [`Self::assemble`]'s own doc comment
    /// lists them - byte for byte the assembly that function used to inline.
    /// The shorter prefixes exist for [`Self::assembly_budget`] and are
    /// reached from nowhere else.
    fn assemble_prefix(&mut self, gpu: &Gpu, gas: &GasState, stage: AssemblyStage) -> Result<()> {
        self.a.zero(gpu)?;
        let m = self.m;
        let scheme: DivScheme = self.ctrl.div_scheme.scheme.into();

        if scheme.needs_gradient() {
            fv::fvc_grad_scalar_scheme(gpu, &self.fvk, &mut self.grad_t, &self.t, m, self.ctrl.grad_scheme)?;
        }
        fv::div_scheme_weights(
            gpu,
            &self.fvk,
            Some(&mut self.w),
            Some(&mut self.bw),
            scheme,
            &self.phi_conv,
            &self.t,
            if scheme.needs_gradient() { Some(&self.grad_t) } else { None },
            m,
        )?;

        self.add_ddt(gpu)?;
        if stage < AssemblyStage::Convection {
            return Ok(());
        }

        fv::fvm_div_gauss(gpu, &self.fvk, &mut self.a, m, &self.phi_conv, &self.w, &self.bw, &self.t, 1.0)?;
        if stage < AssemblyStage::BoundedCorrection {
            return Ok(());
        }

        // SPEC-LIT S26.1. On the MASS flux this is NOT S26's `-T div(u)`
        // physics: `cp rho T = gamma p0/(gamma-1)` is a constant at fixed
        // `p0`, so the part of `Sum_f (rho phi)_f` that IS S25.1's prescribed
        // dilatation contributes exactly zero to this term's domain integral
        // (measured: -2.06e-13 W of a -0.0996 W total). What is left is the
        // discrete continuity residual, which is what S3.1's correction is
        // for - and it is a residual only because S25.1's `Q` is now
        // complete (`update_target_divergence`). Applied unconditionally,
        // and NOT because the case wrote `bounded`: without it the equation
        // is the conservative `div(rho cp phi, T)`, which for an ideal gas
        // at fixed `p0` is identically `(gamma/(gamma-1)) p0 div(u)` and
        // carries no information about `T` at all - S26.1's degeneracy,
        // measured on S32's resolved leg at `Nu` 7092 against 71.68, the
        // channel isothermal to 0.22 K with 500 W/m2 into both walls.
        fv::fvm_div_bounded_correction(gpu, &self.fvk, &mut self.a, m, &self.phi_conv, 1.0)?;
        if stage < AssemblyStage::SchemeCorrection {
            return Ok(());
        }

        if scheme.correction().is_some() {
            fv::fvm_div_correction(gpu, &self.fvk, &mut self.a, m, &self.phi_conv, &self.grad_t, scheme, 1.0)?;
        }
        if stage < AssemblyStage::Laplacian {
            return Ok(());
        }

        fv::fvm_laplacian(gpu, &self.fvk, &mut self.a, m, &self.k_eff_mag_sf.f, &self.k_eff_mag_sf.bf, &self.t, -1.0)?;

        if self.ctrl.sn_grad.applies() {
            fv::fvc_grad_scalar_scheme(gpu, &self.fvk, &mut self.grad_t, &self.t, m, self.ctrl.grad_scheme)?;
            fv::fvm_laplacian_non_orth_correction(
                gpu,
                &self.fvk,
                &mut self.a,
                m,
                &self.k_eff_mag_sf.f,
                &self.k_eff_mag_sf.bf,
                &self.t,
                &self.grad_t,
                self.ctrl.sn_grad,
                -1.0,
            )?;
        }
        if stage < AssemblyStage::Sources {
            return Ok(());
        }

        fv::fvm_su(gpu, &self.fvk, &mut self.a, m, self.sources.q(), 1.0)?;
        // sp is stored as the true, non-positive S_p (SPEC-LIT S3.4/S18); a
        // sink strengthens the diagonal, which is `sign = -1` against
        // `fvm_sp`'s own "sign*sp >= 0 stabilises" convention.
        fv::fvm_sp(gpu, &self.fvk, &mut self.a, m, self.sources.sp(), -1.0)?;
        if stage < AssemblyStage::All {
            return Ok(());
        }

        field_ops::set_field(gpu, &self.fldk, &mut self.dp0dt_su, number(Slot::Dp0dt, 0, gas.dp0dt()), m.n_cells)?;
        // SPEC-LIT (S59.3): a solid has no thermodynamic pressure, so §25.2's
        // term is exactly zero there. A no-op on the single-region path.
        self.mask_dp0dt(gpu)?;
        fv::fvm_su(gpu, &self.fvk, &mut self.a, m, &self.dp0dt_su, 1.0)
    }

    // ----------------------------------------------------------------------
    //  S32.5.5's specified experiment - DIAGNOSTIC, changes no behaviour
    // ----------------------------------------------------------------------

    /// The domain integral of every term this equation assembles, in watts.
    ///
    /// SPEC-LIT S32.5.5 names one experiment and does not run it:
    /// "instrument `fvm_div_bounded_correction`'s domain integral
    /// `-Sum_c cp T_c (div phi_m)_c V_c` on the energy equation and compare
    /// it against the 0.0996 W by which the resolved leg's balance is
    /// short". This is that instrument. It reports the WHOLE budget rather
    /// than the one term, so a reader can see what the other terms carry
    /// instead of taking the one on trust.
    ///
    /// Method: assemble each PREFIX of [`Self::assemble_prefix`], fold the
    /// boundary pair exactly as the solver folds it, and form the domain sum
    /// `Sum_c (A T - b)_c` - [`crate::ldu_ops::amul`] supplying the coupled
    /// (cyclic) coefficient that the fold deliberately leaves in the matrix.
    /// The DIFFERENCE between consecutive prefixes is one term's own domain
    /// integral, its boundary contribution included, in the sign convention
    /// of the assembled left-hand side: an entry `+x` is `x` watts the
    /// left-hand side takes OUT of the domain. The entries sum to
    /// [`EnergyBudget::residual_w`], the row-sum residual of the equation
    /// the solver actually solved, which must be round-off beside the terms
    /// or none of the rest means anything.
    ///
    /// Under-relaxation is deliberately NOT applied: `relax` adds
    /// `(diag' - diag) T` to `A T` and to `b` with the SAME `T` this
    /// function reads, so it cancels out of every entry exactly, and leaving
    /// it out keeps these numbers independent of `t_relax`.
    ///
    /// Reads the state the last [`Self::correct`] left - `phi_conv`, `T`,
    /// `k_eff`, the source registry - and restores [`Self::matrix`]
    /// untouched. Intended to be called once, after a run has converged: it
    /// re-assembles seven times and downloads two cell fields per prefix, so
    /// it has no business inside an iteration loop.
    pub fn assembly_budget(&mut self, gpu: &Gpu, gas: &GasState) -> Result<EnergyBudget> {
        let m = self.m;
        if m.n_cells == 0 {
            return Ok(EnergyBudget::default());
        }
        let mut scratch = GpuLduMatrix::new(gpu, m)?;
        std::mem::swap(&mut self.a, &mut scratch);
        let out = self.assembly_budget_impl(gpu, gas);
        std::mem::swap(&mut self.a, &mut scratch);
        out
    }

    fn assembly_budget_impl(&mut self, gpu: &Gpu, gas: &GasState) -> Result<EnergyBudget> {
        let m = self.m;
        let n = m.n_cells;
        // SPEC-LIT 139.1: `apsi` mirrors `t.f`, so it carries the halo too;
        // its halo tail stays zero and the sums read owned cells only.
        let mut apsi: DevBuf<Scalar> = gpu.zeros(m.n_local())?;

        const STAGES: [AssemblyStage; 7] = [
            AssemblyStage::Ddt,
            AssemblyStage::Convection,
            AssemblyStage::BoundedCorrection,
            AssemblyStage::SchemeCorrection,
            AssemblyStage::Laplacian,
            AssemblyStage::Sources,
            AssemblyStage::All,
        ];
        let mut cum = [0.0f64; 7];
        for (i, stage) in STAGES.iter().enumerate() {
            self.assemble_prefix(gpu, gas, *stage)?;
            ldu_ops::add_boundary_contributions(gpu, &self.lduk, &mut self.a, m)?;
            ldu_ops::amul(gpu, &self.lduk, &mut apsi, &self.t.f, &self.a, m)?;
            let at = gpu.download(&apsi)?;
            let b = gpu.download(&self.a.source)?;
            cum[i] = at
                .iter()
                .zip(b.iter())
                .map(|(&x, &y)| f64::from(x) - f64::from(y))
                .sum();
        }

        // The same term a second, independent way: the correction's OWN
        // matrix, with nothing else in it. `fvm_div_bounded_correction`
        // writes `diag[c] -= Sum_f (+-phi_conv_f)` and touches no other
        // coefficient, so `Sum_c diag_c T_c` IS
        // `-Sum_c cp T_c (div phi_m)_c V_c` - the expression S32.5.5 asks
        // for, formed without differencing two prefixes. If the two
        // disagree, one of them is wrong and neither should be reported.
        self.a.zero(gpu)?;
        fv::fvm_div_bounded_correction(gpu, &self.fvk, &mut self.a, m, &self.phi_conv, 1.0)?;
        let diag = gpu.download(&self.a.diag)?;
        let t = gpu.download(&self.t.f)?;
        let direct: f64 = diag
            .iter()
            .zip(t.iter())
            .map(|(&d, &tv)| f64::from(d) * f64::from(tv))
            .sum();
        // `phi_conv = cp rho_f phi`, so the same diagonal divided by `cp` is
        // the net MASS outflow of each cell, kg/s: zero for a discretely
        // conservative mass flux, and NOT what S25.3's pressure equation
        // constrains - that one prescribes the VOLUMETRIC divergence.
        // The SPLIT S26.1 turns on: the same pass, but on the VOLUMETRIC
        // flux, weighted by the CELL density. `cp rho_c T_c` is constant at
        // fixed `p0`, so this half is that constant times a telescoping sum
        // and is ZERO on a closed domain however large `(div u)_target` is -
        // which is the measurement that refuted "the correction removes the
        // PRESCRIBED dilatation".
        //
        // `phi_vol = phi_conv/(cp rho_f)` recovers the volumetric flux the
        // pressure equation constrained, rather than keeping a second copy
        // of it live through every outer iteration for a diagnostic that
        // runs once.
        let mut phi_vol = GpuSurfaceScalarField::zeros(gpu, m, "phiVolBudget")?;
        field_ops::copy_field(gpu, &self.fldk, &mut phi_vol.f, &self.phi_conv.f, m.n_internal_faces)?;
        field_ops::divide_field(gpu, &self.fldk, &mut phi_vol.f, &self.rho_face.f, m.n_internal_faces)?;
        match &self.cp_field {
            None => field_ops::scale_field(gpu, &self.fldk, &mut phi_vol.f, 1.0 / self.props.cp, m.n_internal_faces)?,
            // SPEC-LIT 133.8: (133.14)'s own `cp_f`.
            Some(f) => field_ops::divide_field(gpu, &self.fldk, &mut phi_vol.f, &f.cp_face.f, m.n_internal_faces)?,
        }
        field_ops::copy_field(gpu, &self.fldk, &mut phi_vol.bf, &self.phi_conv.bf, m.n_boundary_faces)?;
        field_ops::divide_field(gpu, &self.fldk, &mut phi_vol.bf, &self.rho_face.bf, m.n_boundary_faces)?;
        match &self.cp_field {
            None => field_ops::scale_field(gpu, &self.fldk, &mut phi_vol.bf, 1.0 / self.props.cp, m.n_boundary_faces)?,
            Some(f) => field_ops::divide_field(gpu, &self.fldk, &mut phi_vol.bf, &f.cp_face.bf, m.n_boundary_faces)?,
        }

        self.a.zero(gpu)?;
        fv::fvm_div_bounded_correction(gpu, &self.fvk, &mut self.a, m, &phi_vol, 1.0)?;
        let vdiag = gpu.download(&self.a.diag)?;
        let rho = gpu.download(&gas.rho().f)?;
        let vol = gpu.download(&m.v)?;
        let tdiv = gpu.download(&self.target_div)?;
        // SPEC-LIT 133.8: the cell's own `cp_c` with a field, else `props.cp`.
        let cpc: Vec<f64> = match &self.cp_field {
            None => vec![f64::from(self.props.cp); n],
            Some(f) => gpu.download(&f.cp.f)?.into_iter().map(f64::from).collect(),
        };
        let prescribed: f64 = (0..n)
            .map(|i| cpc[i] * f64::from(rho[i]) * f64::from(t[i]) * f64::from(vdiag[i]))
            .sum();
        let target_w: f64 = -(0..n)
            .map(|i| {
                cpc[i] * f64::from(rho[i]) * f64::from(t[i]) * f64::from(vol[i]) * f64::from(tdiv[i])
            })
            .sum::<f64>();

        // SPEC-LIT 133.9: a meter's `-Sum_c q_c V_c`, in the sign of the
        // assembled left-hand side, as `sources_w` carries the whole `q`.
        let metered = |meter: Option<&DevBuf<Scalar>>| -> Result<f64> {
            let Some(q) = meter else { return Ok(0.0) };
            let q = gpu.download(q)?;
            Ok(-(0..n).map(|i| f64::from(q[i]) * f64::from(vol[i])).sum::<f64>())
        };

        let (net_mass, l1_mass, max_mass) = match &self.cp_field {
            None => {
                let inv_cp = 1.0 / f64::from(self.props.cp);
                let net_mass: f64 = -diag.iter().map(|&d| f64::from(d)).sum::<f64>() * inv_cp;
                let l1_mass: f64 = diag.iter().map(|&d| f64::from(d).abs()).sum::<f64>() * inv_cp;
                let max_mass: f64 = diag
                    .iter()
                    .map(|&d| f64::from(d).abs())
                    .fold(0.0f64, f64::max)
                    * inv_cp;
                (net_mass, l1_mass, max_mass)
            }
            // SPEC-LIT 133.8: `cp_f` varies from face to face, so no one
            // number divides the diagonal back to kg/s. The same pass on the
            // mass flux `rho_f phi_f = phi_vol rho_f` does, exactly.
            Some(_) => {
                field_ops::multiply_field(gpu, &self.fldk, &mut phi_vol.f, &self.rho_face.f, m.n_internal_faces)?;
                field_ops::multiply_field(gpu, &self.fldk, &mut phi_vol.bf, &self.rho_face.bf, m.n_boundary_faces)?;
                self.a.zero(gpu)?;
                fv::fvm_div_bounded_correction(gpu, &self.fvk, &mut self.a, m, &phi_vol, 1.0)?;
                let mdiag = gpu.download(&self.a.diag)?;
                let net_mass: f64 = -mdiag.iter().map(|&d| f64::from(d)).sum::<f64>();
                let l1_mass: f64 = mdiag.iter().map(|&d| f64::from(d).abs()).sum::<f64>();
                let max_mass: f64 = mdiag.iter().map(|&d| f64::from(d).abs()).fold(0.0f64, f64::max);
                (net_mass, l1_mass, max_mass)
            }
        };

        Ok(EnergyBudget {
            ddt_w: cum[0],
            convection_w: cum[1] - cum[0],
            bounded_correction_w: cum[2] - cum[1],
            scheme_correction_w: cum[3] - cum[2],
            laplacian_w: cum[4] - cum[3],
            sources_w: cum[5] - cum[4],
            dp0dt_w: cum[6] - cum[5],
            residual_w: cum[6],
            bounded_correction_direct_w: direct,
            net_mass_flux_kg_per_s: net_mass,
            mass_flux_divergence_l1_kg_per_s: l1_mass,
            mass_flux_divergence_max_kg_per_s: max_mass,
            bounded_correction_prescribed_w: prescribed,
            bounded_correction_residual_w: direct - prescribed,
            target_divergence_w: target_w,
            heat_release_w: metered(self.sources.heat_release())?,
            enthalpy_diffusion_w: metered(self.sources.enthalpy_diffusion())?,
        })
    }

    /// SPEC-LIT S25.1: `(div u)_target = Q/(rho cp T) - dp0/dt/(gamma p0)`,
    /// from [`EnergySources::q`] and `gas`'s current `p0`/`dp0dt`. Call before
    /// [`crate::simple::Simple`]'s pressure equation this outer iteration;
    /// `T` here is the CURRENT (pre-solve) field, matching the same lag
    /// `nu_t` and every other coupling coefficient in this crate already
    /// runs at.
    pub fn update_target_divergence(
        &mut self,
        gpu: &Gpu,
        gas: &GasState,
        nut: &GpuScalarField,
        k: &DevBuf<Scalar>,
        nu: Scalar,
    ) -> Result<()> {
        let n = self.m.n_cells;
        if n == 0 {
            return Ok(());
        }
        // SPEC-LIT S59.6. On a conjugate mesh this quantity is not defined by
        // anything in this tree: S25.1's `(div u)_target` is a property of the
        // GAS, it is consumed by a pressure equation that runs on the fluid
        // mesh alone, and `update_conduction_source` below would read
        // `k_eff_mag_sf` on the interface faces - where (S47.9) has put
        // `h_G |Sf|` (W/K) rather than `kappa |Sf|` - and form a flux with the
        // wrong units. Zeroing it in the solid would not fix that; refusing
        // does, and names what would have to be built.
        if self.cht.is_some() {
            return Err(Error::Config(
                "Energy::update_target_divergence on a CONJUGATE mesh (SPEC-LIT                  59.6). S25.1's target divergence is a property of the gas and is                  consumed by a pressure equation that runs on the FLUID mesh                  alone, and S26.1's conduction term would read the interface                  faces' bGammaMagSf, which (S47.9) has overwritten with h_G|Sf|                  in W/K. A low-Mach conjugate driver needs a fluid-prefix view                  of `target_div` and a conduction source that skips the                  interface; neither is built. `crate::cht::flow::run_flow_case`                  runs Simple's INCOMPRESSIBLE pressure equation instead, which                  needs none of it"
                    .to_string(),
            ));
        }
        // S26.1's conduction term is read off `k_eff` and `T`'s Robin triple,
        // so both have to BE there and have to be a self-consistent pair.
        // Building them here rather than reading what the last `correct` left
        // is what makes this function independent of call order - and what
        // makes a RESTART reproduce the continuous run's own first pressure
        // system, which reading stale state does not (SPEC-LIT §31.2's restart
        // gate, `bin/lowmach.rs`'s
        // `restart_matches_a_continuous_run_p0_included`). The prologue is
        // idempotent and `correct` runs it again.
        self.prepare_coefficients(gpu, nut, k, nu, gas)?;
        self.update_conduction_source(gpu)?;
        if let Some((inv_w, mol)) = gas.mixture_cells()? {
            return self.mixture_target_divergence(gpu, gas, inv_w, mol);
        }
        if let Some(mx) = &mut self.mix {
            mx.nparts = 0;
        }
        let inv_gamma_p0 = number(Slot::InvGammaP0, 0, 1.0 / (self.props.gamma * gas.p0()));
        // (137.4)'s `Q = q + sp*T` when a sink is live (SPEC-LIT 137.4).
        let q = self.sources.constraint_q(gpu, &self.t.f)?;
        self.ek.target_divergence(
            gpu,
            &mut self.target_div,
            q,
            &self.cond_div,
            &gas.rho().f,
            &self.t.f,
            self.props.cp,
            inv_gamma_p0,
            number(Slot::Dp0dt, 0, gas.dp0dt()),
            n,
        )
    }

    /// SPEC-LIT (133.21) on every cell, for a gas with a mixture:
    ///
    /// ```text
    /// D_c = Q_c R_s,c/(cp_c p0) + (R T_c/p0) Σ_k (1/W_k - 1/W_N) S_k,c,   R_s,c = R (1/W)_c
    /// (div u)_target,c = D_c - (1/γ_c) (dp0/dt)/p0,                        1/γ_c = 1 - R_s,c/cp_c
    /// ```
    ///
    /// with `Q` §26.1's two halves as [`Self::update_target_divergence`]
    /// has them, `cp_c` the field when one is set (else `props.cp`), `R` and
    /// `p0` the gas's, and `dp0/dt` its lagged value. The same launch leaves
    /// the per-block sums of `D V` and `V/γ` that
    /// [`Self::constraint_integrals`] totals.
    fn mixture_target_divergence(
        &mut self,
        gpu: &Gpu,
        gas: &GasState,
        inv_w: &DevBuf<Acc>,
        mol: &DevBuf<Acc>,
    ) -> Result<()> {
        let n = self.m.n_cells;
        let (cfg, nparts) = solver::reduce_geometry(n);
        if self.mix.is_none() {
            let k = KernelSet::new(gpu, crate::kernels::ENERGY)?;
            self.mix = Some(MixConstraint {
                constraint: k.func("energyMixtureConstraint")?,
                cp_one: gpu.upload(&[self.props.cp])?,
                part_d: gpu.zeros(nparts)?,
                part_g: gpu.zeros(nparts)?,
                nparts: 0,
            });
        }
        let Energy { mix, cp_field, sources, cond_div, t, target_div, m, .. } = self;
        let mx = mix.as_mut().expect("built above");
        if mx.part_d.len() < nparts {
            mx.part_d = gpu.zeros(nparts)?;
            mx.part_g = gpu.zeros(nparts)?;
        }
        let (cp, stride): (&DevBuf<Scalar>, Label) = match cp_field {
            Some(f) => (&f.cp.f, 1),
            None => (&mx.cp_one, 0),
        };
        let r = Acc::from(gas.props().r_universal);
        let p0 = number64(Slot::P0, 0, Acc::from(gas.p0()));
        let dp0dt = number64(Slot::Dp0dt, 0, Acc::from(gas.dp0dt()));
        let nl = n as Label;
        // (137.4)'s `Q = q + sp*T` when a sink is live (SPEC-LIT 137.4).
        let q = sources.constraint_q(gpu, &t.f)?;
        unsafe {
            gpu.stream()
                .launch_builder(&mx.constraint)
                .arg(&mut *target_div)
                .arg(&mut mx.part_d)
                .arg(&mut mx.part_g)
                .arg(q)
                .arg(&*cond_div)
                .arg(&t.f)
                .arg(inv_w)
                .arg(mol)
                .arg(cp)
                .arg(&stride)
                .arg(&m.v)
                .arg(&r)
                .arg(&p0)
                .arg(&dp0dt)
                .arg(&nl)
                .launch(cfg)?;
        }
        mx.nparts = nparts;
        Ok(())
    }

    /// SPEC-LIT (133.22)'s two integrals, `∫ D dV` and `∫ (1/γ) dV`, from
    /// the last [`Self::update_target_divergence`]: the per-block sums of
    /// its launch, read back and totalled on the host in block order, in
    /// f64 in both builds. Refused by name when that target divergence was
    /// not a mixture's.
    pub fn constraint_integrals(&self, gpu: &Gpu) -> Result<ConstraintIntegrals> {
        let Some(mx) = self.mix.as_ref().filter(|x| x.nparts > 0) else {
            return Err(Error::Config(
                "Energy::constraint_integrals: the last target divergence was not a \
                 mixture's; call Energy::update_target_divergence on a GasState with \
                 GasState::use_mixture first (SPEC-LIT 133.10)"
                    .to_string(),
            ));
        };
        if step_graph::recording(gpu) {
            step_graph::leave(gpu, Left::Dilatation, &mx.part_d, mx.nparts)?;
            step_graph::leave(gpu, Left::InvGamma, &mx.part_g, mx.nparts)?;
            // No change of the pressure: the step's end has it.
            return Ok(ConstraintIntegrals { dilatation: 0.0, inv_gamma_volume: 1.0 });
        }
        let d = gpu.download(&mx.part_d)?;
        let g = gpu.download(&mx.part_g)?;
        Ok(ConstraintIntegrals {
            dilatation: d[..mx.nparts].iter().sum(),
            inv_gamma_volume: g[..mx.nparts].iter().sum(),
        })
    }

    /// [`Self::update_target_divergence`] with SPEC-LIT S77.6's volumetric
    /// mass source added: `(div u)_target += mdot'''/rho`, 1/s.
    ///
    /// # Which half of a phase change this is
    ///
    /// Evaporation moves the divergence twice, and only one of the two needs
    /// a line of code:
    ///
    /// * **the energy it moves** enters through `Q`, on its own, because
    ///   `Q` is [`EnergySources::q`] and a parcel coupling that registers
    ///   its convective and vapour enthalpy sources there has already put it
    ///   in both places `Q` is used. Nothing here does that; it is already
    ///   done by the time this runs;
    /// * **the volume the added mass occupies** at fixed `p0` and `T` is
    ///   `S_m/rho`, is not a heat source, cannot be written as one, and is
    ///   what `d_mass` carries.
    ///
    /// S25.1 says `Q` must be `Q` "in BOTH places `Q` is used" and S26.1
    /// measured what it cost when the conduction term was in one and not the
    /// other. This is the same trap with the halves swapped - a term that is
    /// NOT a `Q` and would be invisible if it were assumed to be one - which
    /// is why it is a named argument on its own method rather than folded
    /// into the registry.
    ///
    /// # Why it is a second launch
    ///
    /// `energyTargetDivergence` is not touched. `None` runs exactly the
    /// arithmetic S25.1 always ran, from exactly the same kernel, so a run
    /// with no dispersed phase is bit for bit the run it was before this
    /// method existed - by construction, with nothing measured and nothing
    /// to measure. `Some` costs one extra elementwise `+=` over `n_cells`,
    /// the same `energyAccumulate` [`EnergySources`] uses.
    ///
    /// `d_mass` must be `mdot'''/rho` in 1/s - what
    /// `ParcelCoupling::divergence_source` deposits. Adding `mdot'''` itself
    /// would be off by three orders of magnitude and dimensionally wrong,
    /// and nothing downstream could tell.
    pub fn update_target_divergence_with(
        &mut self,
        gpu: &Gpu,
        gas: &GasState,
        nut: &GpuScalarField,
        k: &DevBuf<Scalar>,
        nu: Scalar,
        d_mass: Option<&DevBuf<Scalar>>,
    ) -> Result<()> {
        self.update_target_divergence(gpu, gas, nut, k, nu)?;
        let n = self.m.n_cells;
        match d_mass {
            None => Ok(()),
            Some(_) if n == 0 => Ok(()),
            Some(d) if d.len() < n => Err(Error::Config(format!(
                "Energy::update_target_divergence_with: the mass source has {} cells, \
                 the mesh has {n} (SPEC-LIT S77.6)",
                d.len()
            ))),
            Some(d) => {
                let Energy { ek, target_div, .. } = self;
                ek.accumulate(gpu, target_div, d, n)
            }
        }
    }

    /// The domain integral of [`Self::update_conduction_source`]'s field, W -
    /// the CONDUCTION half of S25.1/S25.2's `Q`, which telescopes to the net
    /// heat crossing the boundary. `ofgpu-lowmach` adds it to
    /// [`EnergySources::total_q`] before S25.2's `p0` ODE, so the ONE `Q`
    /// S25 defines drives both the divergence constraint and the `p0` ramp.
    /// Zero to round-off on a sealed box with adiabatic walls - which is why
    /// S25.2's decisive gate never saw the omission.
    ///
    /// Valid after [`Self::update_target_divergence`], which is what fills
    /// the field.
    pub fn total_conduction_q(&mut self, gpu: &Gpu) -> Result<Scalar> {
        let n = self.m.n_cells;
        if n == 0 {
            return Ok(0.0);
        }
        solver::device_dot(
            gpu,
            &self.solk,
            &mut self.ws.num,
            &self.cond_div,
            &self.m.v,
            &mut self.ws.partials,
            n,
        )?;
        if step_graph::recording(gpu) {
            step_graph::leave(gpu, Left::ConductionQ, &self.ws.num, 1)?;
            return Ok(0.0);
        }
        Ok(gpu.download(&self.ws.num)?[0])
    }

    /// The coefficient prologue both [`Self::update_target_divergence`] and
    /// [`Self::correct`] need: `rho cp`, `k_eff` (and with it `rho_f`), the
    /// S29.3 thermal wall function's triple, and S32.2's fixed-flux rewrite.
    ///
    /// Idempotent by construction - every step is a pure function of `nut`,
    /// `k`, `nu` and `gas` - so running it twice in one outer iteration costs
    /// a few small kernels and changes nothing. It deliberately does NOT
    /// include `store_old_time`, which is not idempotent and stays in
    /// [`Self::correct`] where it belongs.
    fn prepare_coefficients(
        &mut self,
        gpu: &Gpu,
        nut: &GpuScalarField,
        k: &DevBuf<Scalar>,
        nu: Scalar,
        gas: &GasState,
    ) -> Result<()> {
        self.refresh_rho_cp(gpu, gas)?;
        self.update_k_eff(gpu, nut, gas, nu)?;
        self.update_thermal_wall(gpu, k, &gas.rho().f, nu)?;
        self.update_fixed_flux(gpu)?;
        // SPEC-LIT 120.8's thermal family, off the `k_eff` and the triple
        // the two rewrites above have just rebuilt - a no-op without faces.
        self.refresh_thermal_walls(gpu)?;
        // SPEC-LIT §47.2's triple on both sides of every interface, from the
        // conductance `update_k_eff` has just rebuilt. A no-op on the
        // single-region path, where it does not even evaluate its guard's
        // right-hand side.
        self.update_conjugate_interface(gpu)
    }

    /// SPEC-LIT S26.1: `div(k_eff grad T)` per cell, W/m3 - the CONDUCTION
    /// half of S25.1's `Q`, which this module omitted until S26.1 measured
    /// what the omission cost.
    ///
    /// Formed as `fvc_div(k_eff |Sf| snGrad(T))`, i.e. off exactly the face
    /// flux [`fv::fvm_laplacian`] assembles implicitly, plus the same
    /// non-orthogonal correction the case asked that operator for - so the
    /// number folded into `Q` is the same conduction the energy equation
    /// itself transports, face for face, and its domain integral telescopes
    /// to the boundary heat exactly.
    ///
    /// Reads `k_eff_mag_sf` and `T`'s Robin triple, which
    /// [`Self::prepare_coefficients`] has just rebuilt - a self-consistent
    /// PAIR, which is what makes a `fixedFluxTemperature` face contribute
    /// exactly `q_w |Sf|` whatever `k_eff,wall` is (S32.2's triple is
    /// `fr = 0`, `ref_grad = q_w/k_eff,wall`; a fresh `k_eff` against a stale
    /// `ref_grad` would NOT). There is therefore no start-up or restart lag on
    /// this term: it does not depend on what a previous [`Self::correct`]
    /// left behind, which is what SPEC-LIT §31.2's restart gate checks
    /// (`bin/lowmach.rs`'s `restart_matches_a_continuous_run_p0_included`).
    fn update_conduction_source(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        fv::sn_grad_flux(
            gpu,
            &self.fvk,
            &mut self.cond_flux,
            &self.t,
            &self.k_eff_mag_sf.f,
            &self.k_eff_mag_sf.bf,
            m,
        )?;
        if self.ctrl.sn_grad.applies() {
            fv::fvc_grad_scalar_scheme(gpu, &self.fvk, &mut self.grad_t, &self.t, m, self.ctrl.grad_scheme)?;
            fv::sn_grad_flux_correction(
                gpu,
                &self.fvk,
                &mut self.cond_flux,
                &self.t,
                &self.k_eff_mag_sf.f,
                &self.k_eff_mag_sf.bf,
                &self.grad_t,
                self.ctrl.sn_grad,
                m,
            )?;
        }
        fv::fvc_div_surface(gpu, &self.fvk, &mut self.cond_div, &self.cond_flux, m)
    }

    /// One implicit step, or one outer iteration if the run is steady.
    ///
    /// `phi` is the CURRENT volumetric flux (from
    /// [`crate::momentum::Momentum::phi_hbya`]/the corrected `phi`, not a
    /// mass flux - this function builds the mass flux itself from `gas`).
    /// `nut` is the eddy viscosity the momentum/turbulence equations solved
    /// with this iteration, the same segregated lag every other equation in
    /// this crate reads it with. `k` (the turbulence kinetic energy's cell
    /// field) is read ONLY by [`Self::update_thermal_wall`] - SPEC-LIT S29.3
    /// - and only where [`Self::set_thermal_wall`] has been called; a case
    /// with no thermal wall function may pass any field of the right length
    /// (it is never dereferenced). `nu`, the molecular kinematic viscosity,
    /// is read by that same wall function AND - since SPEC-LIT S37 - by
    /// [`Self::update_k_eff`] whenever [`GasProperties::pr_t_model`] is
    /// [`PrtModel::KaysCrawford`], which forms the turbulent Peclet number
    /// `Pe_t = (nu_t/nu) Pr` from it. Under [`PrtModel::Constant`] it reaches
    /// nothing but the wall function, exactly as before.
    pub fn correct(
        &mut self,
        gpu: &Gpu,
        phi: &GpuSurfaceScalarField,
        nut: &GpuScalarField,
        k: &DevBuf<Scalar>,
        nu: Scalar,
        gas: &GasState,
    ) -> Result<SolverPerformance> {
        let m = self.m;
        let n = m.n_cells;
        if n == 0 {
            return Ok(SolverPerformance::default());
        }
        // SPEC-LIT 139.5: a conjugate stack attached SINCE `set_exchange`
        // would run `update_conjugate_interface`'s rank-local boundary
        // evaluation across a part's processor faces.
        if self.exchange.is_some() && self.cht.is_some() {
            return Err(Error::Config(
                "distflow: a conjugate stack was attached to a decomposed \
                 Energy - the interface update has no exchange yet (PAR-11)"
                    .to_string(),
            ));
        }
        // SPEC-LIT 120.8: a lumped step is assembled from the coefficients
        // `advance_lumped_masses` uploaded for THIS step; solving with the
        // seed triple instead would freeze the lump at its `T_m^0`.
        if !self.thermal_lumps.is_empty() && !self.lumps_ready {
            return Err(Error::Config(format!(
                "Energy::correct: a `lumpedMassTemperature` patch is wired but \
                 advance_lumped_masses has not run for this step - call it once \
                 per time step, after the step is opened and before the first \
                 correct (SPEC-LIT 120.8)"
            )));
        }

        field_ops::store_old_time(gpu, &self.fldk, &mut self.t)?;

        self.prepare_coefficients(gpu, nut, k, nu, gas)?;
        self.update_conv_flux(gpu, phi)?;
        self.refresh_thermal_walls(gpu)?;

        let alpha = self.ctrl.t_relax;
        let sc = self.ctrl.t_solver;
        let mut perf = SolverPerformance::default();

        for _pass in 0..=self.ctrl.n_non_orth_correctors {
            self.assemble(gpu, gas)?;

            ldu_ops::relax(gpu, &self.lduk, &mut self.a, m, &self.t.f, alpha)?;
            ldu_ops::add_boundary_contributions(gpu, &self.lduk, &mut self.a, m)?;

            // SPEC-LIT 139.5: the solve through the part's SPMD Krylov when
            // a route is set, the rank-local `solver::solve` otherwise -
            // the same launches, whichever way.
            perf = match self.route.as_deref_mut() {
                Some(r) => r.solve_component(gpu, &mut self.t.f, &self.a, m, &sc)?,
                None => solver::solve(gpu, &self.solk, &mut self.t.f, &self.a, m, &mut self.ws, &sc)?,
            };

            // SPEC-LIT 139.5: the halo, then the boundary evaluation - or,
            // serially, exactly the `correct_boundary_conditions` call this
            // module always made.
            match self.exchange.as_deref_mut() {
                Some(x) => x.field(gpu, &self.fldk, &mut self.t, m)?,
                None => field_ops::correct_boundary_conditions(gpu, &self.fldk, &mut self.t, m)?,
            }
        }

        // SPEC-LIT §47.2: the interface triple assembled with was built from
        // the PREVIOUS iterate's `T_Q`, which is right for the assembly -
        // `fvLapBoundary`'s interface branch never reads `refValue`, it
        // multiplies `psi[nbr]` implicitly - but leaves the REPORTED face
        // value one iterate stale. Refreshing costs one launch and makes
        // `t.bf`, the interface flux report and the contact-resistance jump
        // consistent with the solution just computed. It is not a second
        // coupling iteration: `T` is not touched. A no-op on the
        // single-region path.
        self.update_conjugate_interface(gpu)?;

        Ok(perf)
    }
}

// ==========================================================================
//  The decomposed seams - SPEC-LIT 139.5 (PAR-11)
// ==========================================================================

impl<'m> Energy<'m> {
    /// SPEC-LIT 139.5 (PAR-11): `T`'s solve through a part's SPMD Krylov;
    /// `None` = [`crate::solver::solve`] as today.
    pub fn set_route(&mut self, route: Option<Box<dyn crate::momentum::ComponentRoute + 'm>>) {
        self.route = route;
    }

    /// SPEC-LIT 139.5: `T`'s halo + boundary evaluation on a part. Refusals
    /// ([`Error::Config`], message starts `distflow: `), checked only when
    /// `x` is `Some`: a convection scheme that needs a far-cell gradient,
    /// a snGrad / corrector count that needs one too, and the conjugate
    /// stack - gradients have no halo on the flow path yet.
    pub fn set_exchange(&mut self, x: Option<Box<dyn crate::distflow::FlowExchange + 'm>>) -> Result<()> {
        if let Some(_) = &x {
            match self.ctrl.div_scheme.scheme {
                DivScheme::Upwind | DivScheme::Central => {}
                other => {
                    return Err(Error::Config(format!(
                        "distflow: divScheme {other:?} needs a cell gradient \
                         at the far cell of a face, and gradients have no \
                         halo on the thermal path yet (PAR-11); a decomposed \
                         Energy runs upwind or central convection only"
                    )));
                }
            }
            if self.ctrl.sn_grad != SnGradScheme::Uncorrected
                || self.ctrl.n_non_orth_correctors > 0
            {
                return Err(Error::Config(format!(
                    "distflow: snGrad {:?} with {} non-orthogonal corrector(s) \
                     adds the correction at the far cell of a face; a \
                     decomposed Energy runs snGrad uncorrected and zero \
                     correctors only",
                    self.ctrl.sn_grad, self.ctrl.n_non_orth_correctors
                )));
            }
            if self.cht.is_some() {
                return Err(Error::Config(
                    "distflow: a decomposed Energy cannot run the conjugate \
                     stack - the interface update has no exchange yet (PAR-11)"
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
    use crate::field::BcKind;
    use crate::wallfunctions::thermal_wall_ref_grad;
    use crate::mesh::{HostMesh, PatchKind};
    use crate::momentum::{BuoyancyCoeffs, BuoyancyForm};

    fn gpu() -> Option<crate::Gpu> {
        crate::Gpu::new(0).ok()
    }

    // ----------------------------------------------------------------------
    //  GasProperties / GasState
    // ----------------------------------------------------------------------

    // ----------------------------------------------------------------------
    //  §93.5  The Mach number a low-Mach run prints and refuses on
    // ----------------------------------------------------------------------

    /// (93.6) IS `|u| / sqrt(gamma R_s T)`: the expected values are computed
    /// here from the same `props.r_s()`/`gamma` the implementation reads, so
    /// the test can only pass if the formula, the max and the volume mean
    /// all agree to rounding.
    #[test]
    fn the_mach_number_is_speed_over_the_isentropic_sound_speed() {
        let props = GasProperties::default();
        let u = [Vec3::new(34.72, 0.0, 0.0), Vec3::new(0.0, 3.0, 4.0)];
        let t = [300.0 as Scalar, 600.0];
        let v = [1.0 as Scalar, 3.0];

        let m0 = 34.72 / (1.4 * props.r_s() * 300.0).sqrt();
        let m1 = 5.0 / (1.4 * props.r_s() * 600.0).sqrt();

        let r = mach_number(&props, &u, &t, &v).expect("two cells");
        assert!((r.max - m0).abs() <= 1e-14 * m0.abs(), "{} vs {m0}", r.max);
        assert_eq!(r.cell_of_max, 0);
        let mean_want = (m0 + 3.0 * m1) / 4.0;
        assert!(
            (r.volume_mean - mean_want).abs() <= 1e-14 * mean_want.abs(),
            "{} vs {mean_want}",
            r.volume_mean
        );

        let e = mach_number(&props, &u[..1], &t, &v).unwrap_err().to_string();
        assert!(e.contains("mach_number"), "{e}");
    }

    /// The refusal of §93.6: strict mode stops the run by name, `-permissive`
    /// warns and continues. Takes the guard FIRST - the flag is process-wide.
    #[test]
    fn a_mach_number_above_the_low_mach_limit_is_refused_by_name() {
        let _g = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);

        let hot = MachReport { max: 0.31, cell_of_max: 7, volume_mean: 0.2 };
        let e = refuse_above_low_mach(&hot, "step 12").unwrap_err().to_string();
        for wanted in ["0.31", "cell 7", "step 12", "0.3", "§25", "-permissive", "ofgpu-compressible"] {
            assert!(e.contains(wanted), "{wanted:?} not in {e}");
        }

        let ok = MachReport { max: LOW_MACH_LIMIT, cell_of_max: 7, volume_mean: 0.2 };
        refuse_above_low_mach(&ok, "step 12").expect("at the limit is not above it");

        crate::io::contract::set_permissive(true);
        refuse_above_low_mach(&hot, "step 12")
            .expect("-permissive warns instead of refusing");
        crate::io::contract::set_permissive(false);
    }

    /// [`GasState::scan`] and [`GasState::mean_mach`] on 1728 cells are the
    /// host's loops to the bit: the largest M and the FIRST of the two cells
    /// that have it, the ranges, the mean; a NaN of any field is seen and is
    /// neither the largest nor the least of anything.
    #[test]
    fn the_scan_on_the_card_is_the_hosts_to_the_bit() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let hm = tiny_box_mesh(12);
        let m = crate::GpuMesh::upload(&g, &hm)?;
        let n = hm.n_cells;
        let props = GasProperties::default();
        let mut gas = GasState::new(&g, &m, props, DomainKind::Open, 101_325.0)?;
        let mut s: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) as Scalar
        };
        let mut u: Vec<Vec3> =
            (0..n).map(|_| Vec3::new(40.0 * next() - 20.0, 40.0 * next() - 20.0, 40.0 * next() - 20.0)).collect();
        let mut t: Vec<Scalar> = (0..n).map(|_| 250.0 + 150.0 * next()).collect();
        for c in [1500usize, 37] {
            u[c] = Vec3::new(90.0, -30.0, 12.5);
            t[c] = 260.0;
        }
        let p: Vec<Scalar> = (0..n).map(|_| 50.0 * next() - 25.0).collect();
        let (mut uf, mut tf, mut pf) =
            (GpuVectorField::zeros(&g, &m, "U")?, GpuScalarField::zeros(&g, &m, "T")?, GpuScalarField::zeros(&g, &m, "p")?);
        tf.f = g.upload(&t)?;
        gas.update_density(&g, &tf)?;
        let (rho, v) = (g.download(&gas.rho().f)?, g.download(&m.v)?);
        let range = |x: &[Scalar]| x.iter().fold([Scalar::INFINITY, Scalar::NEG_INFINITY], |[a, b], &v| [a.min(v), b.max(v)]);
        let bits = |x: [Scalar; 2]| x.map(|x| x.to_bits());

        // Nothing wrong; then a NaN in p, U, T and in a field of the caller's.
        for bad in ["", "p", "U", "T", "Y", "inf"] {
            let (mut u, mut t, mut p, mut y) = (u.clone(), t.clone(), p.clone(), vec![0.0 as Scalar; n]);
            match bad {
                "p" => p[5] = Scalar::NAN,
                "U" => u[37].y = Scalar::NAN,
                "T" => t[37] = Scalar::NAN,
                "Y" => y[n - 1] = Scalar::NAN,
                "inf" => p[n - 1] = Scalar::INFINITY,
                _ => {}
            }
            (uf.f, tf.f, pf.f) = (g.upload(&u)?, g.upload(&t)?, g.upload(&p)?);
            let more = [g.upload(&vec![1.0 as Scalar; n])?, g.upload(&y)?];
            let want = mach_number(&props, &u, &t, &v)?;
            let got = gas.scan(&g, &uf, &tf, &pf, &[&more[0], &more[1]])?;
            assert_eq!(got.mach_max.to_bits(), want.max.to_bits(), "{bad}");
            assert_eq!(got.cell_of_max, want.cell_of_max, "{bad}");
            assert_eq!(got.cell_of_max, if matches!(bad, "U" | "T") { 1500 } else { 37 }, "{bad}");
            assert_eq!((bits(got.t), bits(got.rho)), (bits(range(&t)), bits(range(&rho))), "{bad}");
            assert_eq!(got.finite, bad.is_empty(), "{bad}");
            let mean = gas.mean_mach(&g, &uf, &tf)?;
            assert!(mean.to_bits() == want.volume_mean.to_bits() || (mean.is_nan() && want.volume_mean.is_nan()), "{bad}: {mean:e} {:e}", want.volume_mean);
        }
        Ok(())
    }

    // ----------------------------------------------------------------------
    //  §37  Kays-Crawford's variable turbulent Prandtl number
    // ----------------------------------------------------------------------

    /// The literature form of SPEC-LIT S37.1, written out exactly as the
    /// papers print it, so the rearrangement [`kays_crawford_prt`] evaluates
    /// can be CHECKED against it rather than merely asserted to equal it.
    /// Not used by the solver - it is the thing being checked, and it is the
    /// form that loses precision (see the test that measures where).
    fn kays_crawford_prt_literature(pe_t: f64, c: f64, pr_t_inf: f64) -> f64 {
        let x = c * pe_t;
        let a = pr_t_inf.sqrt();
        1.0 / (1.0 / (2.0 * pr_t_inf) + x / a - x * x * (1.0 - (-1.0 / (x * a)).exp()))
    }

    /// SPEC-LIT S37.2's first limit, DERIVED there and asserted here:
    /// `Pe_t -> 0` gives `Pr_t -> 2 Pr_t_inf`, the conduction-sublayer value.
    /// Exact, not approximate, because the small-`Pe_t` branch returns the
    /// limit itself.
    #[test]
    fn kays_crawford_at_zero_peclet_is_exactly_twice_the_free_stream_value() {
        for pr_t_inf in [0.7 as Scalar, 0.85, 0.9, 1.0] {
            let got = kays_crawford_prt(0.0, KAYS_CRAWFORD_C, pr_t_inf);
            assert_eq!(got, 2.0 * pr_t_inf, "Pe_t = 0, Pr_t_inf = {pr_t_inf}");
        }
        // The number this project's own air cases land on at a wall where a
        // low-Re model has pinned nu_t to zero.
        assert_eq!(kays_crawford_prt(0.0, KAYS_CRAWFORD_C, 0.85), 1.7);
    }

    /// The branch exists because `Pe_t` can be positive and still send the
    /// formula's inner argument to infinity. SPEC-LIT S37.2's own worked
    /// case: at `Pe_t = 1e-300` the literature bracket's third term is
    /// `0 * (1 - exp(-huge))` and the rearranged form's `u*u` overflows -
    /// both have to come out at the limit rather than at NaN.
    #[test]
    fn kays_crawford_at_1e_300_is_still_the_sublayer_limit() {
        let got = kays_crawford_prt(1e-300, KAYS_CRAWFORD_C, 0.85);
        assert!(got.is_finite(), "Pe_t = 1e-300 gave {got}");
        assert_eq!(got, 1.7);
    }

    /// SPEC-LIT S37.2's second limit: `Pe_t -> inf` gives `Pr_t -> Pr_t_inf`,
    /// the free-stream value, approached FROM ABOVE at the rate S37.2
    /// derives - `Pr_t = Pr_t_inf (1 + 1/(6 sqrt(Pr_t_inf) C Pe_t)) + O(Pe_t^-2)`.
    #[test]
    fn kays_crawford_at_large_peclet_approaches_the_free_stream_value_from_above() {
        let (c, p_inf) = (KAYS_CRAWFORD_C, 0.85 as Scalar);
        for pe_t in [1e3 as Scalar, 1e4, 1e5, 1e6] {
            let got = kays_crawford_prt(pe_t, c, p_inf);
            assert!(got > p_inf, "Pe_t = {pe_t}: {got} is not above {p_inf}");
            let want = p_inf * (1.0 + 1.0 / (6.0 * p_inf.sqrt() * c * pe_t));
            // The next term is O(Pe_t^-2), so the first-order estimate has to
            // agree to better than that.
            assert!(
                ((got - want).abs() as f64) < crate::precision::roundoff_tol(10.0 / (pe_t * pe_t) as f64),
                "Pe_t = {pe_t}: {got} against the asymptote {want}"
            );
        }
        assert!((kays_crawford_prt(1e9, c, p_inf) - p_inf).abs() < 1e-9);
    }

    /// The rearrangement is the SAME function, not an approximation to it -
    /// SPEC-LIT S37.2. Checked against the literature form everywhere the
    /// literature form is still trustworthy.
    #[test]
    // f32 (F32-17): the f32-evaluated form disagrees by 2.1e-4, past the 1e-5 cap
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn the_rearranged_form_reproduces_the_literature_form() {
        let (c, p_inf) = (0.3_f64, 0.85_f64);
        let mut worst: f64 = 0.0;
        // 1e-4 .. 1e3 in Pe_t. The upper end is where the LITERATURE form's
        // own cancellation first shows (it is already 3e-10 out at Pe_t = 1e4
        // and 4% out at 1e8), so past it the two forms disagree because the
        // reference is wrong, not the implementation - the next test measures
        // exactly that.
        for i in 0..=140 {
            let pe_t: f64 = 10.0_f64.powf(-4.0 + 0.05 * f64::from(i));
            let want = kays_crawford_prt_literature(pe_t, c, p_inf);
            let got =
                f64::from(kays_crawford_prt(pe_t as Scalar, c as Scalar, p_inf as Scalar));
            worst = worst.max((got - want).abs() / want);
        }
        assert!(worst < 1e-10, "worst relative disagreement {worst:e}");
    }

    /// Why the rearrangement is not cosmetic: at large `Pe_t` the literature
    /// form subtracts two numbers of order `C Pe_t/sqrt(Pr_t_inf)` to leave
    /// one of order `1/Pr_t_inf`, and the digits go with them. Measured here
    /// rather than asserted in a comment.
    #[test]
    fn the_literature_form_is_the_one_that_loses_the_digits() {
        let (c, p_inf) = (0.3_f64, 0.85_f64);
        // The true answer at Pe_t = 1e8 is p_inf to eight decimal places.
        let literature = kays_crawford_prt_literature(1e8, c, p_inf);
        let rearranged =
            f64::from(kays_crawford_prt(1e8 as Scalar, c as Scalar, p_inf as Scalar));
        assert!(
            (rearranged - p_inf).abs() < 1e-7,
            "the rearranged form should sit at the asymptote; it gave {rearranged}"
        );
        assert!(
            (literature - p_inf).abs() > 1e-3,
            "the literature form was expected to have lost its digits by \
             Pe_t = 1e8; it gave {literature}"
        );
    }

    /// The physical statement the correlation exists to make: `Pr_t` falls
    /// MONOTONICALLY from `2 Pr_t_inf` at the wall to `Pr_t_inf` in the free
    /// stream, and never leaves that interval. SPEC-LIT S37.5's own row.
    #[test]
    fn kays_crawford_is_monotone_between_its_two_limits() {
        let (c, p_inf) = (KAYS_CRAWFORD_C, 0.85 as Scalar);
        let mut prev = kays_crawford_prt(0.0, c, p_inf);
        for i in 0..=200 {
            let pe_t: Scalar = 10.0_f64.powf(-8.0 + 0.075 * f64::from(i)) as Scalar;
            let got = kays_crawford_prt(pe_t, c, p_inf);
            assert!(got.is_finite(), "Pe_t = {pe_t} gave {got}");
            assert!(
                got >= p_inf - 1e-12 && got <= 2.0 * p_inf + 1e-12,
                "Pe_t = {pe_t}: {got} is outside [{p_inf}, {}]",
                2.0 * p_inf
            );
            assert!(got <= prev + 1e-12, "Pe_t = {pe_t}: {got} rose above {prev}");
            prev = got;
        }
    }

    /// Nothing in the sweep - denormals, zero and infinity included - comes
    /// back as NaN or as a diffusivity a `k_eff` could not use.
    #[test]
    fn kays_crawford_is_finite_and_positive_everywhere_it_can_be_called() {
        let (c, p_inf) = (KAYS_CRAWFORD_C, 0.85 as Scalar);
        let inputs: [Scalar; 10] =
            [0.0, Scalar::MIN_POSITIVE, 1e-300, 1e-30, 1e-8, 1.0, 1e8, 1e30, crate::SCALAR_HUGE, Scalar::MAX];
        for pe_t in inputs {
            let got = kays_crawford_prt(pe_t, c, p_inf);
            assert!(got.is_finite() && got > 0.0, "Pe_t = {pe_t:e} gave {got}");
        }
        assert_eq!(kays_crawford_prt(Scalar::INFINITY, c, p_inf), p_inf);
    }

    /// SPEC-LIT S13.4 on the selector itself: both spellings are recognised,
    /// anything else is an error that NAMES the menu.
    #[test]
    fn an_unrecognised_prt_model_is_a_13_4_error_naming_the_alternatives() {
        assert_eq!(PrtModel::parse("x", "constant").unwrap(), PrtModel::Constant);
        assert_eq!(PrtModel::parse("x", "KaysCrawford").unwrap(), PrtModel::KaysCrawford);

        let e = PrtModel::parse("physics.fluid.PrtModel", "kaysCrawfordJischa")
            .expect_err("an unknown spelling has to be refused");
        let msg = e.to_string();
        assert!(msg.contains("physics.fluid.PrtModel"), "{msg}");
        assert!(msg.contains("kaysCrawfordJischa"), "{msg}");
        assert!(msg.contains("constant") && msg.contains("KaysCrawford"), "{msg}");
    }

    /// The default has to stay `constant`: every measurement the low-Mach
    /// driver has recorded was made with one, and a default that moved would move
    /// all of them at once (SPEC-LIT S37.4).
    #[test]
    fn the_default_prt_model_is_the_constant_one() {
        assert_eq!(GasProperties::default().pr_t_model, PrtModel::Constant);
        assert_eq!(PrtModel::default(), PrtModel::Constant);
    }

    #[test]
    fn default_air_properties_validate_and_give_the_textbook_r_s() {
        let p = GasProperties::default();
        p.validate().expect("air properties");
        // R/W = 8.314462618/0.0289647 ~= 287.05 J/(kg K) - Incropera/ICAO air.
        assert!((p.r_s() - 287.05).abs() < 0.1, "R_s = {}", p.r_s());
    }

    #[test]
    fn a_non_positive_property_is_refused() {
        assert!(GasProperties { w: 0.0, ..GasProperties::default() }.validate().is_err());
        assert!(GasProperties { cp: -1.0, ..GasProperties::default() }.validate().is_err());
        assert!(GasProperties { gamma: 1.0, ..GasProperties::default() }.validate().is_err());
        assert!(GasProperties { k: 0.0, ..GasProperties::default() }.validate().is_err());
    }

    /// SPEC-LIT S25.3, "they coincide at constant p0 and W - show it in a
    /// test": `(rho(T) - rho(T_ref))*g/rho(T_ref)` and
    /// `crate::momentum::BuoyancyCoeffs::at(T) = g*(T_ref/T - 1)` are the SAME
    /// number at every `T`, not merely as `T -> T_ref`, because
    /// `rho(T)/rho(T_ref) = T_ref/T` exactly for an ideal gas at one `p0`.
    /// This is what licenses reusing `crate::momentum::Momentum` completely
    /// unmodified for the low-Mach solver's velocity/pressure system (the
    /// module doc's first *DESIGN* note).
    #[test]
    // f32 (F32-17): relative disagreement 1.14e-5 at T=294 exceeds the 1e-5 cap
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn buoyancy_matches_the_density_ratio_at_any_deltat() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let hm = tiny_box_mesh(2);
        let m = crate::GpuMesh::upload(&g, &hm)?;

        let props = GasProperties::default();
        let t_ref = 293.15;
        let p0 = props.r_s() * 300.0 * 1.2; // an arbitrary, plausible p0

        let gas = GasState::new(&g, &m, props, DomainKind::Open, p0)?;
        let rho_ref = gas.rho_at(t_ref);

        let buoy = BuoyancyCoeffs {
            g: crate::Vec3::new(0.0, 0.0, -9.81),
            t_ref,
            t_min: 1.0,
            form: BuoyancyForm::DensityRatio,
        };

        // Small, moderate and large delta-T/T, including the large ratio
        // SPEC-LIT S9 itself uses (1173 K against 293 K).
        for t in [294.0, 305.0, 350.0, 600.0, 1173.15] {
            let rho = gas.rho_at(t);
            let density_ratio_force = buoy.g * ((rho - rho_ref) / rho_ref);
            let want = buoy.at(t);

            let diff = (density_ratio_force - want).mag();
            let scale = want.mag().max(1e-12);
            assert!(
                diff / scale < 1e-9,
                "T={t}: (rho-rho_ref)/rho_ref*g = {density_ratio_force:?}, \
                 g*(Tref/T-1) = {want:?}, relative diff {}",
                diff / scale
            );
        }
        Ok(())
    }

    /// SPEC-LIT S25.2, the decisive gate: a sealed box with a heater of known
    /// power `P` raises `p0` at exactly `dp0/dt = (gamma-1)P/V`.
    #[test]
    fn sealed_box_p0_ramp_matches_the_analytic_rate() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let hm = tiny_box_mesh(4);
        let m = crate::GpuMesh::upload(&g, &hm)?;

        let props = GasProperties::default();
        let p0_init = props.r_s() * 300.0 * 1.2;
        let mut gas = GasState::new(&g, &m, props, DomainKind::Sealed, p0_init)?;

        let mut sources = EnergySources::new(&g, &m)?;
        // A uniform heater: q''' = P/V_dom everywhere, so integral(Q)dV = P
        // regardless of how the cells are sized.
        let p_watts: Scalar = 2500.0;
        let q_per_vol = p_watts / m.total_volume;
        let q_field = g.upload(&vec![q_per_vol; hm.n_cells])?;
        sources.register_explicit(&g, &q_field)?;

        let total_q = sources.total_q(&g, &m)?;
        assert!(
            (total_q - p_watts).abs() < 1e-6 * p_watts,
            "integral(Q)dV = {total_q}, expected {p_watts}"
        );

        let dt = 1e-3;
        gas.advance_p0(total_q, dt)?;

        let want_dp0dt = (props.gamma - 1.0) * p_watts / m.total_volume;
        let got = gas.dp0dt();
        let rel = (got - want_dp0dt).abs() / want_dp0dt.abs();
        assert!(
            rel < 1e-3,
            "dp0/dt = {got}, (gamma-1)*P/V = {want_dp0dt}, relative error {rel}"
        );

        // And an open domain with the identical heater does not move p0 at
        // all - S25.2's other half.
        let mut open = GasState::new(&g, &m, props, DomainKind::Open, p0_init)?;
        open.advance_p0(total_q, dt)?;
        assert_eq!(open.dp0dt(), 0.0);
        assert_eq!(open.p0(), p0_init);
        Ok(())
    }

    #[test]
    fn advance_p0_refuses_a_non_finite_input() {
        let Some(g) = gpu() else { return };
        let hm = tiny_box_mesh(2);
        let Ok(m) = crate::GpuMesh::upload(&g, &hm) else { return };
        let props = GasProperties::default();
        let Ok(mut gas) = GasState::new(&g, &m, props, DomainKind::Sealed, 101325.0) else { return };
        assert!(gas.advance_p0(Scalar::NAN, 1e-3).is_err());
        assert!(gas.advance_p0(1.0, -1.0).is_err());
    }

    // ----------------------------------------------------------------------
    //  A 1-D slab: two Dirichlet ends, empty everywhere else
    // ----------------------------------------------------------------------

    fn tiny_box_mesh(n: usize) -> HostMesh {
        let (mut m, points, faces) =
            crate::mesh::topology::tests::box_mesh([n, n, n], crate::Vec3::new(0.1, 0.1, 0.1));
        for p in m.patches.iter_mut() {
            p.kind = PatchKind::Generic;
            p.type_name = "patch".to_string();
        }
        m.compute_geometry(&points, &faces).expect("box geometry");
        m.build_cell_face_maps();
        m
    }

    /// `N` cells along `x`, a fixed condition at both ends, `empty` on every
    /// other face - the same construction `scalar_transport::tests::slab`
    /// uses, duplicated rather than shared because it lives in a `#[cfg(test)]`
    /// module private to that file.
    fn slab(n: usize, h: Scalar) -> HostMesh {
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

    /// Build an `Energy` over `slab(n, h)`, laminar (`nu_t = 0` everywhere,
    /// so `k_eff = k` exactly), no flow, steady `p0`.
    fn laminar_slab_energy<'m>(
        gpu: &crate::Gpu,
        hm: &HostMesh,
        m: &'m crate::GpuMesh,
        props: GasProperties,
        steady: bool,
        delta_t: Scalar,
    ) -> Result<(Energy<'m>, GpuScalarField, GpuSurfaceScalarField)> {
        let ctrl = EnergyControls {
            t_solver: SolverControls {
                tolerance: 1e-14,
                rel_tol: 0.0,
                max_iter: 2000,
                check_interval: 1,
                ..SolverControls::default()
            },
            t_relax: 1.0,
            steady,
            delta_t,
            sn_grad: SnGradScheme::Uncorrected,
            ddt: if steady { DdtScheme::SteadyState } else { DdtScheme::Euler },
            ..EnergyControls::default()
        };
        let e = Energy::new(gpu, m, ctrl, props)?;
        let nut = GpuScalarField::zeros(gpu, m, "nut")?;
        let phi = GpuSurfaceScalarField::zeros(gpu, m, "phi")?;
        let _ = hm;
        Ok((e, nut, phi))
    }

    fn set_dirichlet_ends(gpu: &crate::Gpu, hm: &HostMesh, t: &mut GpuScalarField, t0: Scalar, t1: Scalar) -> Result<()> {
        let nbf = hm.n_boundary_faces;
        let mut kind = vec![BcKind::Empty as Label; nbf];
        let mut fr = vec![0.0 as Scalar; nbf];
        let mut rv = vec![0.0 as Scalar; nbf];
        for (p, pi) in hm.patches.iter().enumerate() {
            if p < 2 {
                let v = if p == 0 { t0 } else { t1 };
                for k in 0..pi.size {
                    kind[pi.start + k] = BcKind::FixedValue as Label;
                    fr[pi.start + k] = 1.0;
                    rv[pi.start + k] = v;
                }
            }
        }
        gpu.write(&mut t.bc_kind, &kind)?;
        gpu.write(&mut t.fr, &fr)?;
        gpu.write(&mut t.ref_value, &rv)?;
        Ok(())
    }

    /// **SPEC-LIT §86.5 row 4, and §86.2's whole claim.** The species
    /// equation's mass flux IS this equation's, measured rather than
    /// asserted.
    ///
    /// §26 convects `T` with `phi_conv = cp * (phi * rho_f)` and §86 convects
    /// `Y` with `phi_m = phi * rho_f`, both from `interpolate_linear` of the
    /// same §25 `rho` and the same §14 `phi`. If those are one construction
    /// then `phi_conv` is `cp` times `phi_m` in EVERY BIT, on every internal
    /// and every boundary face - a single-precision multiply of the same two
    /// operands, and nothing else between them.
    ///
    /// This is what makes §86's budget close rather than merely improve: the
    /// mass the energy equation carries out of a cell and the mass the
    /// species equation carries out of it are the same kilograms, so the two
    /// cannot disagree about how much mass crossed a face. A second, private
    /// interpolation here would be individually reasonable and would put the
    /// two equations on different fluxes - §19's requirement 3, one field up.
    #[test]
    fn the_species_mass_flux_is_the_energy_equation_s_own() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        const N: usize = 12;
        let h: Scalar = 0.01;
        let hm = slab(N, h);
        let m = crate::GpuMesh::upload(&g, &hm)?;

        let nu: Scalar = 1.5e-5;
        let props = GasProperties::default();
        let (mut e, nut, mut phi) = laminar_slab_energy(&g, &hm, &m, props, false, 0.002)?;

        // A flux with structure, so the comparison is not a field of zeros.
        g.write(
            &mut phi.f,
            &(0..hm.n_internal_faces)
                .map(|i| 1e-4 * (0.6 + ((i as Scalar) * 0.31).sin()))
                .collect::<Vec<_>>(),
        )?;
        g.write(
            &mut phi.bf,
            &(0..hm.n_boundary_faces)
                .map(|i| 1e-4 * (0.2 + ((i as Scalar) * 0.17).cos()))
                .collect::<Vec<_>>(),
        )?;

        e.initialise(&g)?;
        set_dirichlet_ends(&g, &hm, e.field_mut(), 320.0, 300.0)?;
        e.initialise(&g)?;

        let mut gas = GasState::new(&g, &m, props, DomainKind::Open, 101325.0)?;
        gas.update_density(&g, e.field())?;

        // §26's own two lines, in their own order.
        e.update_k_eff(&g, &nut, &gas, nu)?;
        e.update_conv_flux(&g, &phi)?;

        // §86's, on the same rho and the same phi.
        let mut st = crate::scalar_transport::ScalarTransport::new(
            &g,
            &hm,
            &m,
            "Y_A",
            crate::scalar_transport::ScalarTransportCoeffs::default(),
            crate::io::case::TurbulenceControls {
                k_relax: 1.0,
                steady: false,
                delta_t: 0.002,
                sn_grad: SnGradScheme::Uncorrected,
                ..crate::io::case::TurbulenceControls::default()
            },
        )?;
        st.use_mass_weighting(&g)?;
        st.initialise(&g)?;
        let u = crate::field::GpuVectorField::zeros(&g, &m, "U")?;
        let flow = crate::turbulence::FlowState::new(&u, &phi, nu);
        st.correct_with_density(&g, &flow, &nut, None, Some(gas.rho()))?;

        let pc_i = g.download(&e.phi_conv.f)?;
        let pc_b = g.download(&e.phi_conv.bf)?;
        let pm = st.mass_flux().expect("mass weighted");
        let pm_i = g.download(&pm.f)?;
        let pm_b = g.download(&pm.bf)?;

        let cp = props.cp;
        let mut nonzero = 0usize;
        for (i, (&a, &b)) in pc_i.iter().zip(pm_i.iter()).enumerate() {
            if b != 0.0 {
                nonzero += 1;
            }
            assert_eq!(
                a,
                b * cp,
                "internal face {i}: the energy equation convects with {a} and the \
                 species equation with {b}*cp - they are not the same flux"
            );
        }
        for (i, (&a, &b)) in pc_b.iter().zip(pm_b.iter()).enumerate() {
            assert_eq!(a, b * cp, "boundary face {i}: {a} against {b}*cp");
        }
        assert!(nonzero > hm.n_internal_faces / 2, "the test compared a field of zeros");
        Ok(())
    }

    /// SPEC-LIT S37.3: `energyKEffKaysCrawford` has to reproduce the host
    /// [`kays_crawford_prt`] on every face, INCLUDING the two end branches -
    /// the same discipline `wallfunctions::thermal_wall_device_agrees_with_the_host_law`
    /// holds the thermal wall function to. `nu_t` is seeded across fourteen
    /// decades plus an exact zero, so both branches and the whole span
    /// between them are exercised on the device, not only on the host.
    #[test]
    fn kays_crawford_device_agrees_with_the_host_correlation() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        const N: usize = 16;
        let h: Scalar = 0.01;
        let hm = slab(N, h);
        let m = crate::GpuMesh::upload(&g, &hm)?;

        let nu: Scalar = 1.5e-5;
        let props = GasProperties {
            pr: 0.71,
            pr_t: 0.85,
            pr_t_model: PrtModel::KaysCrawford,
            ..GasProperties::default()
        };
        let (mut e, mut nut, _phi) = laminar_slab_energy(&g, &hm, &m, props, true, 1.0)?;

        // nu_t/nu from 0 (a resolved wall under a low-Re model) up through
        // the log layer and past it, one cell per decade.
        let nut_cells: Vec<Scalar> = (0..N)
            .map(|i| {
                if i == 0 {
                    0.0
                } else {
                    nu * (10.0 as Scalar).powf(-7.0 + i as Scalar)
                }
            })
            .collect();
        g.write(&mut nut.f, &nut_cells)?;
        field_ops::correct_boundary_conditions(&g, &FieldKernels::new(&g)?, &mut nut, &m)?;

        let gas = GasState::new(&g, &m, props, DomainKind::Open, 101325.0)?;
        e.initialise(&g)?;
        let mut gas = gas;
        gas.update_density(&g, e.field())?;

        e.update_k_eff(&g, &nut, &gas, nu)?;

        // Rebuild the face fields the kernel was handed, so the comparison is
        // against the SAME interpolated rho_f/nu_t_f rather than against a
        // second interpolation that could differ in the last bit.
        let rho_f = g.download(&e.rho_face.f)?;
        let nut_f = g.download(&e.nut_face.f)?;
        let k_eff_f = g.download(&e.k_eff_face.f)?;

        let mut worst: f64 = 0.0;
        let mut saw_sublayer_limit = false;
        let mut saw_free_stream = false;
        for i in 0..m.n_internal_faces {
            let pe_t = (nut_f[i] / nu) * props.pr;
            let prt = kays_crawford_prt(pe_t, KAYS_CRAWFORD_C, props.pr_t);
            saw_sublayer_limit |= (prt - 2.0 * props.pr_t).abs() < 1e-6;
            saw_free_stream |= (prt - props.pr_t).abs() < 1e-3;
            let want = props.k + rho_f[i] * nut_f[i] * props.cp / prt;
            let got = f64::from(k_eff_f[i]);
            worst = worst.max((got - f64::from(want)).abs() / f64::from(want).abs().max(1e-300));
        }
        assert!(worst < 1e-12, "worst relative host/device disagreement {worst:e}");
        assert!(saw_sublayer_limit, "the sweep never reached the 2*Pr_t_inf branch");
        assert!(saw_free_stream, "the sweep never reached the Pr_t_inf asymptote");

        // And the CONSTANT model on the identical field is the old formula,
        // exactly - the default has to be bit-for-bit what it always was.
        let props_c = GasProperties { pr_t_model: PrtModel::Constant, ..props };
        let (mut ec, _n2, _p2) = laminar_slab_energy(&g, &hm, &m, props_c, true, 1.0)?;
        ec.initialise(&g)?;
        ec.update_k_eff(&g, &nut, &gas, nu)?;
        let k_eff_c = g.download(&ec.k_eff_face.f)?;
        for i in 0..m.n_internal_faces {
            let want = props_c.k + rho_f[i] * nut_f[i] * props_c.cp / props_c.pr_t;
            assert_eq!(k_eff_c[i], want, "face {i}: the constant branch moved");
        }
        Ok(())
    }

    /// SPEC-LIT S26.1: the CONDUCTION half of S25.1's `Q` telescopes to the
    /// heat crossing the boundary, exactly, and for ANY temperature field -
    /// which is what makes it safe to fold into `(div u)_target`.
    ///
    /// SPEC-LIT S77.6: the volumetric mass source in the target divergence,
    /// and the two things about it that are easy to get wrong.
    ///
    /// **1. `None` is the old path, bit for bit.** Not "close enough" and
    /// not "within tolerance": the same kernel, the same arguments, and then
    /// nothing. Every case in this repository with no dispersed phase is in
    /// that state, so S25.1's every previous measurement is unmoved because
    /// no code ran.
    ///
    /// **2. The ENERGY of a phase change is already in `Q` and the VOLUME is
    /// not.** A parcel coupling registers its heat on [`EnergySources`], and
    /// `energyTargetDivergence` reads that registry - so the moment the heat
    /// is registered it is in `(div u)_target` with no further code at all.
    /// The mass term is a different animal: it is not a heat source, it
    /// cannot be written as one, and if it is assumed to arrive the same way
    /// it silently does not. S25.1 lost its conduction term to exactly that
    /// asymmetry once (S26.1); this test is the guard against the second
    /// time.
    #[test]
    fn the_target_divergence_takes_the_mass_source_and_takes_the_heat_through_q() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        const N: usize = 10;
        let h: Scalar = 0.02;
        let hm = slab(N, h);
        let m = crate::GpuMesh::upload(&g, &hm)?;
        let props = GasProperties { k: 0.5, cp: 1000.0, ..GasProperties::default() };
        let (mut e, nut, _phi) = laminar_slab_energy(&g, &hm, &m, props, true, 1.0)?;
        // A LUMPY temperature, adiabatic ends: `rho cp T` is then a real
        // divisor and every cell has a different one, so a term that
        // happened to cancel on a uniform field cannot pass by accident.
        let nbf = hm.n_boundary_faces;
        let lumpy: Vec<Scalar> = (0..N)
            .map(|i| 300.0 + 25.0 * ((i * 7 % 5) as Scalar) - 2.0 * (i as Scalar))
            .collect();
        {
            let f = e.field_mut();
            let mut kind = vec![BcKind::Empty as Label; nbf];
            for (pi_i, pi) in hm.patches.iter().enumerate() {
                if pi_i < 2 {
                    for k in 0..pi.size {
                        kind[pi.start + k] = BcKind::ZeroGradient as Label;
                    }
                }
            }
            g.write(&mut f.bc_kind, &kind)?;
            g.write(&mut f.fr, &vec![0.0 as Scalar; nbf])?;
            g.write(&mut f.ref_value, &vec![0.0 as Scalar; nbf])?;
            g.write(&mut f.ref_grad, &vec![0.0 as Scalar; nbf])?;
            g.write(&mut f.f, &lumpy)?;
        }
        e.initialise(&g)?;
        let mut gas = GasState::new(&g, &m, props, DomainKind::Open, 101325.0)?;
        gas.update_density(&g, e.field())?;
        let k_cell = g.zeros::<Scalar>(hm.n_cells.max(1))?;

        // ---- 1. no mass source: the same numbers, to the bit ------------
        e.update_target_divergence(&g, &gas, &nut, &k_cell, 1.5e-5)?;
        let plain = g.download(e.target_divergence())?;
        e.update_target_divergence_with(&g, &gas, &nut, &k_cell, 1.5e-5, None)?;
        let none = g.download(e.target_divergence())?;
        for c in 0..N {
            assert_eq!(
                plain[c].to_bits(),
                none[c].to_bits(),
                "cell {c}: `None` moved a bit of the target divergence"
            );
        }

        // ---- 2. a mass source is added, exactly ------------------------
        let d: Vec<Scalar> = (0..N).map(|i| 1e-3 * (1.0 + i as Scalar)).collect();
        let dbuf = g.upload(&d)?;
        e.update_target_divergence_with(&g, &gas, &nut, &k_cell, 1.5e-5, Some(&dbuf))?;
        let with = g.download(e.target_divergence())?;
        for c in 0..N {
            let want = plain[c] + d[c];
            assert!(
                (with[c] - want).abs() <= 1e-15 * want.abs(),
                "cell {c}: {} against {want}",
                with[c]
            );
        }

        // ---- 3. and the heat arrives through `Q` with no code at all ----
        //
        // Register a volumetric heat sink of the size an evaporating spray
        // would deposit - a few hundred kW/m3 - and the target divergence
        // moves WITHOUT anyone passing it anything.
        let rho = g.download(&gas.rho().f)?;
        let t = g.download(&e.field().f)?;
        // The heat that goes WITH `d`: an evaporation rate `mdot = rho d`
        // takes `h_v` per kilogram out of the gas.
        const H_V: Scalar = 2.44e6;
        let q: Vec<Scalar> = (0..N).map(|i| -H_V * rho[i] * d[i]).collect();
        let qbuf = g.upload(&q)?;
        e.sources_mut().register_explicit(&g, &qbuf)?;
        e.update_target_divergence_with(&g, &gas, &nut, &k_cell, 1.5e-5, None)?;
        let hot = g.download(e.target_divergence())?;
        for c in 0..N {
            let want = plain[c] + q[c] / (rho[c] * props.cp * t[c]);
            assert!(
                (hot[c] - want).abs() as f64
                    <= crate::precision::roundoff_tol(1e-12) * want.abs() as f64,
                "cell {c}: the registry's heat did not reach the divergence: {} vs {want}",
                hot[c]
            );
            // Evaporation cools, so it CONTRACTS the gas, and the mass it
            // adds expands it: the two have opposite signs and the cooling
            // is the larger by about an order of magnitude for water in air.
            assert!(hot[c] < plain[c], "cell {c}: a heat sink expanded the gas");
        }
        // The two halves of an evaporating cell, side by side: the cooling
        // contracts the gas by `h_v/(cp T)` for every unit of volume the
        // added mass expands it by - about 8 for water in air near ambient.
        // A mist puts the gas into NET contraction, and this is the number
        // that says so.
        let cool = (plain[0] - hot[0]).abs();
        let want = H_V / (props.cp * t[0]);
        assert!(
            ((cool / d[0] - want).abs() as f64) <= crate::precision::roundoff_tol(1e-9) * want as f64,
            "the contraction/expansion ratio is {} and h_v/(cp T) is {want}",
            cool / d[0]
        );
        assert!(want > 5.0 && want < 12.0, "h_v/(cp T) = {want}");
        Ok(())
    }

    /// Two identities, both independent of convergence:
    ///
    /// * every boundary face adiabatic (`zeroGradient`) - the domain integral
    ///   is ZERO. That is the divergence theorem, and it is why S25.2's
    ///   decisive sealed-box gate never saw the omission S26.1 closes.
    /// * ONE `fixedFluxTemperature` face and the rest adiabatic - the domain
    ///   integral is EXACTLY `q_w |Sf|`, whatever `k_eff,wall` and whatever
    ///   `T` are, because S32.2's triple (`fr = 0`,
    ///   `refGrad = q_w/k_eff,wall`) makes that product exact.
    ///
    /// A deliberately LUMPY `T` and a cell-varying `nu_t` are seeded in both,
    /// so a term that happened to vanish on a smooth field with a uniform
    /// `k_eff` cannot pass by accident. The second case also checks the field
    /// CELL BY CELL against the laplacian matrix's own operator.
    #[test]
    fn the_conduction_source_telescopes_to_the_boundary_heat() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        const N: usize = 12;
        let h: Scalar = 0.02;
        let hm = slab(N, h);
        let m = crate::GpuMesh::upload(&g, &hm)?;
        let props = GasProperties { k: 0.5, cp: 1000.0, ..GasProperties::default() };
        let nbf = hm.n_boundary_faces;

        let lumpy: Vec<Scalar> = (0..N)
            .map(|i| 300.0 + 40.0 * ((i * 7 % 5) as Scalar) - 3.0 * (i as Scalar))
            .collect();
        let nut_cell: Vec<Scalar> = (0..N).map(|i| 1e-3 * (1.0 + (i % 3) as Scalar)).collect();

        // ---- 1. every face adiabatic: the integral is zero ---------------
        {
            let (mut e, mut nut, _phi) = laminar_slab_energy(&g, &hm, &m, props, true, 1.0)?;
            g.write(&mut nut.f, &nut_cell)?;
            g.write(&mut nut.bf, &vec![1e-3 as Scalar; nbf])?;
            {
                let f = e.field_mut();
                let mut kind = vec![BcKind::Empty as Label; nbf];
                for (p, pi) in hm.patches.iter().enumerate() {
                    if p < 2 {
                        for k in 0..pi.size {
                            kind[pi.start + k] = BcKind::ZeroGradient as Label;
                        }
                    }
                }
                g.write(&mut f.bc_kind, &kind)?;
                g.write(&mut f.fr, &vec![0.0 as Scalar; nbf])?;
                g.write(&mut f.ref_value, &vec![0.0 as Scalar; nbf])?;
                g.write(&mut f.ref_grad, &vec![0.0 as Scalar; nbf])?;
                g.write(&mut f.f, &lumpy)?;
            }
            e.initialise(&g)?;
            let mut gas = GasState::new(&g, &m, props, DomainKind::Open, 101325.0)?;
            gas.update_density(&g, e.field())?;
            let k_cell = g.zeros::<Scalar>(hm.n_cells.max(1))?;
            e.update_target_divergence(&g, &gas, &nut, &k_cell, 1.5e-5)?;
            let q_cond = f64::from(e.total_conduction_q(&g)?);
            // Judged against the largest single face flux in the same field,
            // so this is a cancellation test and not a statement about small
            // numbers.
            let flux = g.download(&e.cond_flux.f)?;
            let scale = flux.iter().map(|v| f64::from(*v).abs()).fold(1.0f64, f64::max);
            assert!(
                q_cond.abs() < crate::precision::roundoff_tol(1e-10) * scale,
                "adiabatic box: integral(div(k_eff grad T)) dV = {q_cond}, \
                 face-flux scale {scale}"
            );
        }

        // ---- 2. one fixed-flux face, the rest adiabatic ------------------
        let q_w: Scalar = 250.0;
        {
            let (mut e, mut nut, _phi) = laminar_slab_energy(&g, &hm, &m, props, true, 1.0)?;
            g.write(&mut nut.f, &nut_cell)?;
            g.write(&mut nut.bf, &vec![1e-3 as Scalar; nbf])?;
            {
                let f = e.field_mut();
                let mut kind = vec![BcKind::Empty as Label; nbf];
                let mut rv = vec![0.0 as Scalar; nbf];
                for (p, pi) in hm.patches.iter().enumerate() {
                    match p {
                        0 => {
                            for k in 0..pi.size {
                                kind[pi.start + k] = BcKind::FixedFluxTemperature as Label;
                                rv[pi.start + k] = q_w;
                            }
                        }
                        1 => {
                            for k in 0..pi.size {
                                kind[pi.start + k] = BcKind::ZeroGradient as Label;
                            }
                        }
                        _ => {}
                    }
                }
                g.write(&mut f.bc_kind, &kind)?;
                g.write(&mut f.fr, &vec![0.0 as Scalar; nbf])?;
                g.write(&mut f.ref_value, &rv)?;
                g.write(&mut f.ref_grad, &vec![0.0 as Scalar; nbf])?;
                g.write(&mut f.f, &lumpy)?;
            }
            let mut faces = vec![false; nbf];
            for k in 0..hm.patches[0].size {
                faces[hm.patches[0].start + k] = true;
            }
            e.set_fixed_flux_walls(&g, &faces)?;
            e.initialise(&g)?;
            let mut gas = GasState::new(&g, &m, props, DomainKind::Open, 101325.0)?;
            gas.update_density(&g, e.field())?;
            let k_cell = g.zeros::<Scalar>(hm.n_cells.max(1))?;
            e.update_target_divergence(&g, &gas, &nut, &k_cell, 1.5e-5)?;

            let area: f64 = (0..hm.patches[0].size)
                .map(|k| f64::from(hm.b_mag_sf[hm.patches[0].start + k]))
                .sum();
            let want = f64::from(q_w) * area;
            let got = f64::from(e.total_conduction_q(&g)?);
            assert!(
                (got - want).abs() < crate::precision::roundoff_tol(1e-9) * want.abs(),
                "fixed-flux wall: integral(div(k_eff grad T)) dV = {got}, want q_w*A = {want}"
            );

            // ---- 3. and per CELL it is the laplacian's own operator ------
            //
            // `Energy::assemble` adds `fvm_laplacian(..., -1.0)`, so a matrix
            // holding only that term reports
            // `(A T - b)_c = -V_c div(k_eff grad T)_c`. Same face flux, two
            // assemblies; if they disagree, the explicit form is not the
            // implicit one and S26.1's `Q` is not the conduction the equation
            // itself transports.
            let mut a = GpuLduMatrix::new(&g, &m)?;
            fv::fvm_laplacian(
                &g,
                &e.fvk,
                &mut a,
                &m,
                &e.k_eff_mag_sf.f,
                &e.k_eff_mag_sf.bf,
                e.field(),
                -1.0,
            )?;
            ldu_ops::add_boundary_contributions(&g, &e.lduk, &mut a, &m)?;
            let mut at: DevBuf<Scalar> = g.zeros(hm.n_cells)?;
            ldu_ops::amul(&g, &e.lduk, &mut at, &e.field().f, &a, &m)?;
            let at_h = g.download(&at)?;
            let b_h = g.download(&a.source)?;
            let cond = g.download(&e.cond_div)?;
            for c in 0..hm.n_cells {
                let from_matrix = -(f64::from(at_h[c]) - f64::from(b_h[c])) / f64::from(hm.v[c]);
                let from_flux = f64::from(cond[c]);
                assert!(
                    (from_matrix - from_flux).abs()
                        <= crate::precision::roundoff_tol(1e-9) * (1.0 + from_matrix.abs()),
                    "cell {c}: explicit div(k_eff grad T) {from_flux} against the \
                     laplacian matrix's own {from_matrix}"
                );
            }
        }
        Ok(())
    }

    /// Steady slab conduction, fixed flux at `x=0`, fixed value at `x=L`:
    /// the exact solution is linear in `x`, and the discrete Gauss laplacian
    /// on a uniform orthogonal mesh reproduces a linear field exactly.
    #[test]
    fn steady_slab_fixed_flux_gives_an_exact_linear_profile() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        const N: usize = 10;
        let h: Scalar = 0.02;
        let hm = slab(N, h);
        let m = crate::GpuMesh::upload(&g, &hm)?;

        let props = GasProperties { k: 0.5, cp: 1000.0, ..GasProperties::default() };
        let (mut e, nut, phi) = laminar_slab_energy(&g, &hm, &m, props, true, 1.0)?;

        let gas = GasState::new(&g, &m, props, DomainKind::Open, 101325.0)?;

        let q_w: Scalar = 200.0; // W/m2, INTO the domain at x=0
        let t_l: Scalar = 300.0; // fixed value at x=L

        {
            let f = e.field_mut();
            let nbf = hm.n_boundary_faces;
            let mut kind = vec![BcKind::Empty as Label; nbf];
            let mut fr = vec![0.0 as Scalar; nbf];
            let mut rv = vec![0.0 as Scalar; nbf];
            let mut rg = vec![0.0 as Scalar; nbf];
            for (p, pi) in hm.patches.iter().enumerate() {
                match p {
                    0 => {
                        // x=0: fixed flux. `ref_grad` is the OUTWARD-normal
                        // derivative (SPEC-LIT S2.4's `Delta_b`, evaluated
                        // from the cell to the boundary face); at the xmin
                        // patch the outward normal is -x, so a profile that
                        // FALLS with +x (`dT/dx = -q_w/k`, heat flowing in
                        // +x) has a POSITIVE outward-normal derivative,
                        // `dT/dn = -dT/dx = +q_w/k`.
                        for k in 0..pi.size {
                            kind[pi.start + k] = BcKind::FixedValue as Label;
                            fr[pi.start + k] = 0.0;
                            rg[pi.start + k] = flux_to_grad(q_w, props.k);
                        }
                    }
                    1 => {
                        for k in 0..pi.size {
                            kind[pi.start + k] = BcKind::FixedValue as Label;
                            fr[pi.start + k] = 1.0;
                            rv[pi.start + k] = t_l;
                        }
                    }
                    _ => {}
                }
            }
            g.write(&mut f.bc_kind, &kind)?;
            g.write(&mut f.fr, &fr)?;
            g.write(&mut f.ref_value, &rv)?;
            g.write(&mut f.ref_grad, &rg)?;
            g.write(&mut f.f, &vec![t_l; hm.n_cells])?;
        }
        e.initialise(&g)?;
        let mut gas = gas;
        gas.update_density(&g, e.field())?;

        // No thermal wall function in this test - `set_thermal_wall` was
        // never called, so `k`/`nu` below are never read.
        let k = g.zeros::<Scalar>(hm.n_cells.max(1))?;
        for _ in 0..3 {
            e.correct(&g, &phi, &nut, &k, 0.0, &gas)?;
        }

        // T(x) = T_L + (q_w/k) * (L - x), so dT/dx = -q_w/k everywhere.
        let got = g.download(&e.field().f)?;
        let l = N as Scalar * h;
        let slope = -q_w / props.k;
        for i in 0..N {
            let x = (i as Scalar + 0.5) * h;
            let want = t_l + slope * (x - l);
            assert!(
                (got[i] - want).abs() < 1e-6 * (1.0 + want.abs()),
                "cell {i}: T={}, want {want} (x={x})",
                got[i]
            );
        }
        Ok(())
    }

    /// Build the same slab as [`steady_slab_fixed_flux_gives_an_exact_linear_profile`]
    /// but through [`BcKind::FixedFluxTemperature`]/[`Energy::set_fixed_flux_walls`]
    /// (SPEC-LIT §32.2) rather than a hand-set triple, with a UNIFORM but
    /// NONZERO eddy viscosity so `k_eff_wall != props.k` - the case that
    /// would expose a wall condition that silently used the molecular `k`
    /// (or a `k_eff_wall` computed once and never refreshed) instead of the
    /// CURRENT per-face `k_eff_wall` §32.2 asks for. `gas.update_density` is
    /// called once, before the loop, exactly as the test above - `rho` stays
    /// at its uniform initial value for the whole run, so `k_eff_wall` is a
    /// single known constant throughout and every check below is closed-form.
    #[allow(clippy::too_many_arguments)]
    fn fixed_flux_slab<'m>(
        gpu: &crate::Gpu,
        hm: &HostMesh,
        m: &'m crate::GpuMesh,
        props: GasProperties,
        q_w: Scalar,
        t_l: Scalar,
        nut_val: Scalar,
    ) -> Result<(Energy<'m>, GpuScalarField, GpuSurfaceScalarField, GasState<'m>, Scalar)> {
        let (mut e, mut nut, phi) = laminar_slab_energy(gpu, hm, m, props, true, 1.0)?;
        let nbf = hm.n_boundary_faces;

        gpu.write(&mut nut.f, &vec![nut_val; hm.n_cells])?;
        gpu.write(&mut nut.bf, &vec![nut_val; nbf])?;

        {
            let f = e.field_mut();
            let mut kind = vec![BcKind::Empty as Label; nbf];
            let mut fr = vec![0.0 as Scalar; nbf];
            let mut rv = vec![0.0 as Scalar; nbf];
            for (p, pi) in hm.patches.iter().enumerate() {
                match p {
                    // x=0: the fixed-flux patch - `q` lives in `ref_value`,
                    // exactly the `ThermalWallFunction`-style "seeded once,
                    // read every iteration" convention (SPEC-LIT §32.2).
                    0 => {
                        for k in 0..pi.size {
                            kind[pi.start + k] = BcKind::FixedFluxTemperature as Label;
                            fr[pi.start + k] = 0.0;
                            rv[pi.start + k] = q_w;
                        }
                    }
                    1 => {
                        for k in 0..pi.size {
                            kind[pi.start + k] = BcKind::FixedValue as Label;
                            fr[pi.start + k] = 1.0;
                            rv[pi.start + k] = t_l;
                        }
                    }
                    _ => {}
                }
            }
            gpu.write(&mut f.bc_kind, &kind)?;
            gpu.write(&mut f.fr, &fr)?;
            gpu.write(&mut f.ref_value, &rv)?;
            gpu.write(&mut f.f, &vec![t_l; hm.n_cells])?;
        }

        let mut faces = vec![false; nbf];
        for k in 0..hm.patches[0].size {
            faces[hm.patches[0].start + k] = true;
        }
        e.set_fixed_flux_walls(gpu, &faces)?;

        e.initialise(gpu)?;
        let mut gas = GasState::new(gpu, m, props, DomainKind::Open, 101325.0)?;
        gas.update_density(gpu, e.field())?;

        let cp_over_prt = props.cp / props.pr_t;
        let rho0 = props_rho_at(props, t_l);
        let k_eff_wall = props.k + rho0 * nut_val * cp_over_prt;

        Ok((e, nut, phi, gas, k_eff_wall))
    }

    /// `rho = p0/(R_s T)` at the SAME `p0`/`T` [`fixed_flux_slab`] seeds
    /// `GasState` with - a tiny host mirror so the tests above do not need to
    /// download `gas.rho()` just to predict `k_eff_wall` in closed form.
    fn props_rho_at(props: GasProperties, t: Scalar) -> Scalar {
        101325.0 / (props.r_s() * t)
    }

    /// SPEC-LIT §32.2's one-cell analytic check: after a SINGLE
    /// [`Energy::correct`] call (no need to iterate to convergence - the
    /// fixed-flux triple is exact at whatever `T_P`/`k_eff_wall` the matrix
    /// was assembled with, every single call), the flux face's `ref_grad`
    /// must equal `q_w / k_eff_wall` EXACTLY, with `k_eff_wall` the CURRENT
    /// per-face value (molecular `k` plus the eddy term from the uniform,
    /// nonzero `nut` this test sets) - not the molecular `props.k` alone,
    /// which is what a wall condition that ignored `k_eff_wall` entirely
    /// would produce instead.
    #[test]
    fn fixed_flux_triple_is_exact_after_one_iteration() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        const N: usize = 6;
        let h: Scalar = 0.02;
        let hm = slab(N, h);
        let m = crate::GpuMesh::upload(&g, &hm)?;

        let props = GasProperties { k: 0.5, cp: 1000.0, ..GasProperties::default() };
        let q_w: Scalar = 200.0;
        let t_l: Scalar = 300.0;
        let nut_val: Scalar = 0.01;

        let (mut e, nut, phi, gas, k_eff_wall) =
            fixed_flux_slab(&g, &hm, &m, props, q_w, t_l, nut_val)?;

        // Sanity: the eddy term genuinely dominates here, so a test that
        // passed with the molecular `props.k` instead would be caught.
        assert!(
            k_eff_wall > 5.0 * props.k,
            "k_eff_wall = {k_eff_wall} should be well above molecular k = {}",
            props.k
        );

        let k_cell = g.zeros::<Scalar>(hm.n_cells.max(1))?;
        e.correct(&g, &phi, &nut, &k_cell, 0.0, &gas)?;

        let fr = g.download(&e.field().fr)?;
        let rg = g.download(&e.field().ref_grad)?;
        let bf0 = hm.patches[0].start;
        assert_eq!(fr[bf0], 0.0, "fixedFluxTemperature must stay fr = 0");

        let want = flux_to_grad(q_w, k_eff_wall);
        assert!(
            (rg[bf0] - want).abs() < 1e-9 * want.abs(),
            "ref_grad = {}, want q_w/k_eff_wall = {want}",
            rg[bf0]
        );

        // And the identity §32.2 actually cares about: the flux the matrix
        // sees, k_eff_wall * ref_grad, is exactly q_w - whatever k_eff_wall
        // happens to be.
        let flux = k_eff_wall * rg[bf0];
        assert!(
            (flux - q_w).abs() < 1e-9 * q_w.abs(),
            "k_eff_wall * ref_grad = {flux}, want q_w = {q_w}"
        );
        Ok(())
    }

    /// SPEC-LIT §32.2: the imposed flux comes back out of the ASSEMBLED
    /// equation, not just out of the boundary triple in isolation - the
    /// steady conduction profile this converges to has EXACTLY the slope
    /// `-q_w/k_eff_wall`, with the turbulent `k_eff_wall` this test's
    /// nonzero `nut` implies, not the molecular `props.k` alone.
    #[test]
    fn fixed_flux_temperature_reproduces_q_through_the_assembled_equation() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        const N: usize = 10;
        let h: Scalar = 0.02;
        let hm = slab(N, h);
        let m = crate::GpuMesh::upload(&g, &hm)?;

        let props = GasProperties { k: 0.5, cp: 1000.0, ..GasProperties::default() };
        let q_w: Scalar = 200.0;
        let t_l: Scalar = 300.0;
        let nut_val: Scalar = 0.01;

        let (mut e, nut, phi, gas, k_eff_wall) =
            fixed_flux_slab(&g, &hm, &m, props, q_w, t_l, nut_val)?;

        let k_cell = g.zeros::<Scalar>(hm.n_cells.max(1))?;
        for _ in 0..5 {
            e.correct(&g, &phi, &nut, &k_cell, 0.0, &gas)?;
        }

        // T(x) = T_L + (q_w/k_eff_wall) * (L - x).
        let got = g.download(&e.field().f)?;
        let l = N as Scalar * h;
        let slope = -q_w / k_eff_wall;
        for i in 0..N {
            let x = (i as Scalar + 0.5) * h;
            let want = t_l + slope * (x - l);
            assert!(
                (got[i] - want).abs() < 1e-6 * (1.0 + want.abs()),
                "cell {i}: T={}, want {want} (x={x}, k_eff_wall={k_eff_wall})",
                got[i]
            );
        }
        Ok(())
    }

    /// Abramowitz & Stegun 7.1.26, |error| < 1.5e-7 - a public-domain
    /// rational approximation used HERE ONLY, to check the solver against the
    /// analytic erf solution; not part of the solver itself.
    fn erf(x: Scalar) -> Scalar {
        let x = x as f64;
        let sign = if x < 0.0 { -1.0 } else { 1.0 };
        let x = x.abs();
        let a1 = 0.254829592;
        let a2 = -0.284496736;
        let a3 = 1.421413741;
        let a4 = -1.453152027;
        let a5 = 1.061405429;
        let pp = 0.3275911;
        let t = 1.0 / (1.0 + pp * x);
        let y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * (-x * x).exp();
        (sign * y) as Scalar
    }

    /// 1-D transient conduction, fixed-T ends, against the erf solution for a
    /// semi-infinite solid (Incropera S5.7) - SPEC-LIT S26's decisive test,
    /// including the 2nd-order-in-space convergence check.
    ///
    /// The domain is long enough, and the run short enough, that the far end
    /// (fixed at the initial temperature) never feels the disturbance to
    /// better than the tolerance checked here - it stands in for the
    /// semi-infinite solid the closed form assumes.
    #[test]
    // f32 (F32-17): the observed refinement ratio 2.72 vs 3 is an order statement
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn one_d_transient_conduction_matches_erf_at_second_order() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        let alpha: Scalar = 1.0e-4; // an arbitrary, convenient diffusivity
        let k_mol: Scalar = 1.0;
        let cp: Scalar = 1.0;
        // alpha = k/(rho cp)  =>  rho = k/(alpha cp)
        let rho_val = k_mol / (alpha * cp);
        let props = GasProperties { k: k_mol, cp, ..GasProperties::default() };
        let r_s = props.r_s();
        let t_far: Scalar = 300.0;
        let t_wall: Scalar = 400.0;
        let p0 = rho_val * r_s * t_far;

        let time: Scalar = 4.0;
        let l: Scalar = 12.0 * (alpha * time).sqrt(); // >> the diffusion length

        let mut errors = Vec::new();
        for &n in &[40usize, 80usize] {
            let h = l / n as Scalar;
            let hm = slab(n, h);
            let m = crate::GpuMesh::upload(&g, &hm)?;

            let ctrl = EnergyControls {
                t_solver: SolverControls {
                    tolerance: 1e-14,
                    rel_tol: 0.0,
                    max_iter: 2000,
                    check_interval: 1,
                    ..SolverControls::default()
                },
                t_relax: 1.0,
                steady: false,
                delta_t: 1.0, // overwritten per step below
                sn_grad: SnGradScheme::Uncorrected,
                ddt: DdtScheme::Euler,
                ..EnergyControls::default()
            };

            // dt small enough for O(dt) time error to stay well below the
            // spatial O(h^2) error being measured.
            let steps = 4000;
            let dt = time / steps as Scalar;
            let ctrl = EnergyControls { delta_t: dt, ..ctrl };

            let mut e = Energy::new(&g, &m, ctrl, props)?;
            let mut gas = GasState::new(&g, &m, props, DomainKind::Open, p0)?;
            let nut = GpuScalarField::zeros(&g, &m, "nut")?;
            let phi = GpuSurfaceScalarField::zeros(&g, &m, "phi")?;

            {
                let f = e.field_mut();
                set_dirichlet_ends(&g, &hm, f, t_wall, t_far)?;
                g.write(&mut f.f, &vec![t_far; hm.n_cells])?;
            }
            e.initialise(&g)?;
            // Seeded ONCE, from the uniform T = t_far the run starts at, and
            // held fixed for the whole transient: this test validates the
            // energy equation's discretisation order at CONSTANT properties,
            // decoupled from the ideal-gas rho(T) feedback the buoyancy and
            // p0-ramp tests cover separately. Letting rho track T here would
            // make alpha = k/(rho cp) vary by up to (t_wall-t_far)/t_far
            // across the domain, and the erf solution below assumes it does
            // not.
            gas.update_density(&g, e.field())?;

            // No thermal wall function in this test.
            let k = g.zeros::<Scalar>(hm.n_cells.max(1))?;
            for _ in 0..steps {
                e.correct(&g, &phi, &nut, &k, 0.0, &gas)?;
            }

            let got = g.download(&e.field().f)?;
            let mut max_err: Scalar = 0.0;
            for i in 0..n {
                let x = (i as Scalar + 0.5) * h;
                let want = t_far + (t_wall - t_far) * (1.0 - erf(x / (2.0 * (alpha * time).sqrt())));
                max_err = max_err.max((got[i] - want).abs());
            }
            errors.push(max_err);
        }

        // Halving h should quarter the error (2nd order); demand at least a
        // factor of 3 to leave room for the discrete-vs-continuous mismatch
        // right at the wall face, which this test does not try to correct
        // for.
        let ratio = errors[0] / errors[1];
        assert!(
            ratio > 3.0,
            "errors were {errors:?}; ratio {ratio} is not close to the \
             4x a 2nd-order scheme should give when h is halved"
        );
        Ok(())
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT §29.3 - the Jayatilleke thermal wall function's wiring
    // ----------------------------------------------------------------------

    /// [`Energy::set_thermal_wall`] plus one [`Energy::correct`] must rewrite
    /// the `thermalWallFunction` face's triple to exactly
    /// [`crate::wallfunctions::thermal_wall_ref_grad`]'s answer, evaluated at
    /// the cell temperature as it stood BEFORE this call (`update_thermal_wall`
    /// runs before `assemble`, so it reads the still-previous `T_P`) and at
    /// `k_eff_wall = props.k` exactly - `nut` is zero everywhere in this
    /// laminar test, so S26's `k_eff = k + rho cp nu_t/Pr_t` has nothing to
    /// add. This is the wall-BC WIRING test; [`thermal_wall_ref_grad`]'s own
    /// module in `src/wallfunctions.rs` is where the LAW itself is pinned
    /// down.
    #[test]
    fn set_thermal_wall_rewrites_the_triple_through_correct() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        const N: usize = 6;
        let h: Scalar = 0.05;
        let hm = slab(N, h);
        let m = crate::GpuMesh::upload(&g, &hm)?;

        let props = GasProperties { k: 0.03, cp: 1006.0, ..GasProperties::default() };
        let (mut e, nut, phi) = laminar_slab_energy(&g, &hm, &m, props, true, 1.0)?;

        let wc = WallFunctionCoeffs::default();
        let mut faces = vec![false; hm.n_boundary_faces];
        let wall_patch = &hm.patches[0]; // xmin, same convention every other slab test here uses
        for i in 0..wall_patch.size {
            faces[wall_patch.start + i] = true;
        }
        e.set_thermal_wall(&g, wc, &faces)?;

        let t_w: Scalar = 350.0;
        let t_init: Scalar = 300.0;
        {
            let f = e.field_mut();
            let nbf = hm.n_boundary_faces;
            let mut kind = vec![BcKind::Empty as Label; nbf];
            let mut fr = vec![0.0 as Scalar; nbf];
            let mut rv = vec![0.0 as Scalar; nbf];
            for (p, pi) in hm.patches.iter().enumerate() {
                if p == 0 {
                    for k in 0..pi.size {
                        kind[pi.start + k] = BcKind::ThermalWallFunction as Label;
                        fr[pi.start + k] = 1.0; // field_setup's own seed for this kind
                        rv[pi.start + k] = t_w;
                    }
                } else {
                    for k in 0..pi.size {
                        kind[pi.start + k] = BcKind::ZeroGradient as Label;
                    }
                }
            }
            g.write(&mut f.bc_kind, &kind)?;
            g.write(&mut f.fr, &fr)?;
            g.write(&mut f.ref_value, &rv)?;
            g.write(&mut f.f, &vec![t_init; hm.n_cells])?;
        }
        e.initialise(&g)?;

        let mut gas = GasState::new(&g, &m, props, DomainKind::Open, 101_325.0)?;
        gas.update_density(&g, e.field())?;

        let k_val: Scalar = 0.02;
        let nu: Scalar = 1.5e-5;
        let k_dev = g.upload(&vec![k_val; hm.n_cells])?;

        e.correct(&g, &phi, &nut, &k_dev, nu, &gas)?;

        let wall_face = wall_patch.start;
        let wall_cell = hm.b_face_cells[wall_face] as usize;
        let rho_host = g.download(&gas.rho().f)?;
        let y = hm.b_y[wall_face];

        let want = thermal_wall_ref_grad(
            t_w,
            t_init, // T_P as it stood before `correct` ran
            k_val,
            y,
            nu,
            rho_host[wall_cell],
            props.cp,
            props.pr,
            props.pr_t,
            wc.kappa,
            wc.e,
            wc.cmu,
            props.k, // k_eff_wall: nut = 0 everywhere, so k_eff = k exactly
            1e-15,
        )
        .expect("a positive standoff and k_eff must produce a ref_grad");

        let got_fr = g.download(&e.field().fr)?;
        let got_grad = g.download(&e.field().ref_grad)?;

        assert_eq!(
            got_fr[wall_face], 0.0,
            "ThermalWallFunction must rewrite fr to the fixedGradient degenerate form"
        );
        assert!(
            (got_grad[wall_face] - want).abs() <= 1e-9 * want.abs().max(1e-9),
            "wall face ref_grad {}, wanted {want}",
            got_grad[wall_face]
        );

        // Every OTHER boundary face is untouched: it never entered
        // `ThermalWallData`'s face list, so `fr` still holds whatever
        // `field_setup`/the test itself seeded (`zeroGradient`'s `fr = 0`,
        // coincidentally the same number - checked via `bc_kind` instead).
        let got_kind = g.download(&e.field().bc_kind)?;
        for (bf, &k) in got_kind.iter().enumerate() {
            if bf != wall_face {
                assert_ne!(k, BcKind::ThermalWallFunction as Label);
            }
        }

        Ok(())
    }

    // ----------------------------------------------------------------------
    //  EnergySources
    // ----------------------------------------------------------------------

    #[test]
    fn registered_sources_sum_and_clear() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let hm = tiny_box_mesh(2);
        let m = crate::GpuMesh::upload(&g, &hm)?;
        let mut s = EnergySources::new(&g, &m)?;

        let a = g.upload(&vec![10.0 as Scalar; hm.n_cells])?;
        let b = g.upload(&vec![5.0 as Scalar; hm.n_cells])?;
        s.register_explicit(&g, &a)?;
        s.register_explicit(&g, &b)?;

        let q = g.download(s.q())?;
        assert!(q.iter().all(|&v| (v - 15.0).abs() < 1e-12), "{q:?}");

        s.clear(&g)?;
        let q = g.download(s.q())?;
        assert!(q.iter().all(|&v| v == 0.0));

        // SPEC-LIT §100.12: the implicit half accumulates and clears the same
        // way, and a registration after a clear is the source ONCE - the rule
        // step 4d of `run_flow_case` rests on.
        let c = g.upload(&vec![-2.0 as Scalar; hm.n_cells])?;
        let d = g.upload(&vec![-3.0 as Scalar; hm.n_cells])?;
        s.register_explicit(&g, &a)?;
        s.register_implicit_sink(&g, &c)?;
        s.register_implicit_sink(&g, &d)?;
        let sp = g.download(s.sp())?;
        assert!(sp.iter().all(|&v| v == -5.0), "{sp:?}");
        s.clear(&g)?;
        assert!(g.download(s.sp())?.iter().all(|&v| v == 0.0));
        s.register_explicit(&g, &a)?;
        let q = g.download(s.q())?;
        assert!(q.iter().all(|&v| v == 10.0), "cleared and registered again: {q:?}");
        Ok(())
    }

    #[test]
    fn a_mismatched_registration_is_refused() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let hm = tiny_box_mesh(3);
        let m = crate::GpuMesh::upload(&g, &hm)?;
        let mut s = EnergySources::new(&g, &m)?;
        let too_short = g.upload(&vec![1.0 as Scalar; 1])?;
        assert!(s.register_explicit(&g, &too_short).is_err());
        Ok(())
    }

    /// SPEC-LIT 137.4: with a sink live, `constraint_q` is (137.4)'s
    /// `Q = q + sp*T` exactly - the buffer `total_q` integrates too - and
    /// with no sink it is `q` itself, bitwise the same numbers.
    #[test]
    fn constraint_q_reads_the_sink() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let hm = slab(3, 0.1);
        let m = crate::GpuMesh::upload(&g, &hm)?;
        let mut s = EnergySources::new(&g, &m)?;
        let q = g.upload(&vec![1.0 as Scalar, 2.0, 3.0])?;
        let sp = g.upload(&vec![-1.0 as Scalar, -2.0, -0.5])?;
        let t = g.upload(&vec![10.0 as Scalar, 20.0, 30.0])?;
        s.register_explicit(&g, &q)?;
        s.register_implicit_sink(&g, &sp)?;
        let qc = g.download(s.constraint_q(&g, &t)?)?;
        for (i, want) in [-9.0 as Scalar, -38.0, -12.0].into_iter().enumerate() {
            assert_eq!(qc[i].to_bits(), want.to_bits(), "cell {i}");
        }
        // The power balance integrates the same buffer, over the cell
        // volumes, to the same watts.
        let v = g.download(&m.v)?;
        let want: Scalar = qc.iter().zip(v).map(|(qv, vv)| qv * vv).sum();
        let total = s.total_q(&g, &m)?;
        assert!(
            (total - want).abs() <= 1e-12 * want.abs(),
            "total_q {total}, wanted {want}"
        );

        // A cleared registry: no sink, no launch, `q` itself bitwise.
        s.clear(&g)?;
        s.register_explicit(&g, &q)?;
        let got = g.download(s.constraint_q(&g, &t)?)?;
        let plain = g.download(s.q())?;
        for (i, (a, b)) in got.iter().zip(plain).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "cell {i}");
        }
        Ok(())
    }

    // ----------------------------------------------------------------------
    //  §13.4 contract
    // ----------------------------------------------------------------------

    #[test]
    fn an_unsupported_ddt_scheme_is_a_loud_error_naming_the_alternatives() {
        let _guard = crate::io::contract::permissive_test_guard();
        crate::io::contract::set_permissive(false);
        let e = reconcile_ddt(DdtScheme::LocalEuler).unwrap_err().to_string();
        assert!(e.contains("localEuler"), "{e}");
        assert!(e.contains("backward"), "{e}");
        assert!(e.contains("permissive"), "{e}");

        let e = reconcile_ddt(DdtScheme::CrankNicolson(0.9)).unwrap_err().to_string();
        assert!(e.contains("CrankNicolson"), "{e}");
    }

    #[test]
    fn steadystate_euler_and_backward_are_unaffected() {
        assert_eq!(reconcile_ddt(DdtScheme::SteadyState).unwrap(), DdtScheme::SteadyState);
        assert_eq!(reconcile_ddt(DdtScheme::Euler).unwrap(), DdtScheme::Euler);
        assert_eq!(reconcile_ddt(DdtScheme::Backward).unwrap(), DdtScheme::Backward);
    }

    #[test]
    fn flux_to_grad_is_the_plain_division() {
        assert!((flux_to_grad(200.0, 0.5) - 400.0).abs() < 1e-12);
    }

    // ------------------------------------------------------------------
    //  SPEC-LIT 81.7: the CUDA-graph capture gate
    // ------------------------------------------------------------------

    /// One energy correction captures, and three replays are bit-for-bit
    /// three per-launch corrections.
    #[test]
    fn the_energy_correction_replays_bitwise() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };

        const N: usize = 8;
        let h: Scalar = 0.02;
        let hm = slab(N, h);
        let m = crate::GpuMesh::upload(&g, &hm)?;
        let props = GasProperties { k: 0.5, cp: 1000.0, ..GasProperties::default() };

        // Read-only inputs, shared by both instances.
        let nut = GpuScalarField::zeros(&g, &m, "nut")?;
        let phi = GpuSurfaceScalarField::zeros(&g, &m, "phi")?;
        let gas = GasState::new(&g, &m, props, DomainKind::Open, 101325.0)?;
        let k = g.zeros::<Scalar>(hm.n_cells.max(1))?;

        // `fixed_iters`: the adaptive residual test reads a flag back to the
        // host, which SPEC-LIT 81.3 refuses inside a capture by name.
        let ctrl = EnergyControls {
            t_solver: SolverControls {
                tolerance: 1e-14,
                rel_tol: 0.0,
                max_iter: 4,
                fixed_iters: true,
                report_residuals: false,
                ..SolverControls::default()
            },
            t_relax: 1.0,
            steady: false,
            delta_t: 1e-3,
            sn_grad: SnGradScheme::Uncorrected,
            ddt: DdtScheme::Euler,
            ..EnergyControls::default()
        };

        let report = crate::capture::capture_replays_bitwise(
            &g,
            "energy (SPEC-LIT 25)",
            || {
                let mut e = Energy::new(&g, &m, ctrl, props)?;
                g.write(&mut e.field_mut().f, &vec![320.0 as Scalar; hm.n_cells])?;
                e.initialise(&g)?;
                Ok(e)
            },
            |e: &mut Energy| e.correct(&g, &phi, &nut, &k, 0.0, &gas).map(|_| ()),
            |e: &Energy| {
                Ok(vec![
                    crate::capture::field(&g, "T", e.field())?,
                    ("T boundary", g.download(&e.field().bf)?),
                ])
            },
        )
        .expect("SPEC-LIT 81.7: energy must capture and replay bitwise");
        println!("  energy: {report}");
        Ok(())
    }

    // ------------------------------------------------------------------
    //  SPEC-LIT 100.10: the fluid's conductivity as a curve in T
    // ------------------------------------------------------------------

    /// SPEC-LIT §100.10: the fluid's conductivity as a curve in T.
    mod conductivity_curve {
        use super::*;

        fn replay_ctrl() -> EnergyControls {
            EnergyControls {
                t_solver: SolverControls {
                    tolerance: 1e-14,
                    rel_tol: 0.0,
                    max_iter: 4,
                    fixed_iters: true,
                    report_residuals: false,
                    ..SolverControls::default()
                },
                t_relax: 1.0,
                steady: false,
                delta_t: 1e-3,
                sn_grad: SnGradScheme::Uncorrected,
                ddt: DdtScheme::Euler,
                ..EnergyControls::default()
            }
        }

        #[test]
        fn a_flat_conductivity_curve_gives_the_constant_k_eff_and_the_constant_field() -> Result<()> {
            let Some(g) = gpu() else { return Ok(()) };

            let hm = slab(8, 0.02);
            let m = crate::GpuMesh::upload(&g, &hm)?;
            let props = GasProperties { k: 0.5, cp: 1000.0, ..GasProperties::default() };
            let nut = GpuScalarField::zeros(&g, &m, "nut")?;
            let phi = GpuSurfaceScalarField::zeros(&g, &m, "phi")?;
            let gas = GasState::new(&g, &m, props, DomainKind::Open, 101325.0)?;
            let k = g.zeros::<Scalar>(hm.n_cells.max(1))?;
            let p = crate::properties::Property::table(
                "regions/air/fluid/kappa",
                &[(250.0, 0.5), (500.0, 0.5)],
            )?;

            let mut a = Energy::new(&g, &m, replay_ctrl(), props)?;
            g.write(&mut a.field_mut().f, &vec![320.0 as Scalar; hm.n_cells])?;
            a.initialise(&g)?;
            let mut b = Energy::new(&g, &m, replay_ctrl(), props)?;
            b.set_conductivity_curve(&g, "regions/air/fluid/kappa", &p, hm.n_cells, hm.n_boundary_faces)?;
            g.write(&mut b.field_mut().f, &vec![320.0 as Scalar; hm.n_cells])?;
            b.initialise(&g)?;

            a.correct(&g, &phi, &nut, &k, 0.0, &gas)?;
            b.correct(&g, &phi, &nut, &k, 0.0, &gas)?;

            let ka = g.download(a.k_eff_wall())?;
            let kb = g.download(b.k_eff_wall())?;
            let mut worst_wall = 0.0 as Scalar;
            for (x, y) in ka.iter().zip(kb.iter()) {
                worst_wall = worst_wall.max((*x - *y).abs() / x.abs().max(1e-300));
            }
            let ta = g.download(&a.field().f)?;
            let tb = g.download(&b.field().f)?;
            let mut worst_t = 0.0 as Scalar;
            for (x, y) in ta.iter().zip(tb.iter()) {
                worst_t = worst_t.max((*x - *y).abs() / x.abs().max(1e-300));
            }
            println!(
                "  flat curve vs constant: worst k_eff wall gap = {worst_wall:.3e}, worst T gap = {worst_t:.3e}"
            );
            assert!(worst_wall <= 1e-14, "k_eff wall disagrees: {worst_wall:.3e}");
            assert!(worst_t <= 1e-14, "T disagrees: {worst_t:.3e}");
            Ok(())
        }

        /// SPEC-LIT §100.10 check: the curve path captures and replays bitwise.
        #[test]
        fn the_energy_correction_with_a_conductivity_curve_replays_bitwise() -> Result<()> {
            let Some(g) = gpu() else { return Ok(()) };

            let hm = slab(8, 0.02);
            let m = crate::GpuMesh::upload(&g, &hm)?;
            let props = GasProperties { k: 0.5, cp: 1000.0, ..GasProperties::default() };
            let nut = GpuScalarField::zeros(&g, &m, "nut")?;
            let phi = GpuSurfaceScalarField::zeros(&g, &m, "phi")?;
            let gas = GasState::new(&g, &m, props, DomainKind::Open, 101325.0)?;
            let k = g.zeros::<Scalar>(hm.n_cells.max(1))?;
            let p = crate::properties::Property::table(
                "regions/air/fluid/kappa",
                &[(250.0, 0.3), (500.0, 0.7)],
            )?;

            let report = crate::capture::capture_replays_bitwise(
                &g,
                "energy curve (SPEC-LIT 100.10)",
                || {
                    let mut e = Energy::new(&g, &m, replay_ctrl(), props)?;
                    e.set_conductivity_curve(
                        &g,
                        "regions/air/fluid/kappa",
                        &p,
                        hm.n_cells,
                        hm.n_boundary_faces,
                    )?;
                    g.write(&mut e.field_mut().f, &vec![320.0 as Scalar; hm.n_cells])?;
                    e.initialise(&g)?;
                    Ok(e)
                },
                |e: &mut Energy| e.correct(&g, &phi, &nut, &k, 0.0, &gas).map(|_| ()),
                |e: &Energy| {
                    Ok(vec![
                        crate::capture::field(&g, "T", e.field())?,
                        ("T boundary", g.download(&e.field().bf)?),
                        ("k_eff wall", g.download(e.k_eff_wall())?),
                    ])
                },
            )
            .expect("SPEC-LIT 81.7/100.10: the curve path must capture and replay bitwise");
            println!("  energy curve: {report}");
            Ok(())
        }

        /// SPEC-LIT §100.10 check: Kays-Crawford's `Pr_t` is refused with a
        /// curve, naming the branch and the setting.
        #[test]
        fn a_conductivity_curve_under_kays_crawford_is_refused_by_name() -> Result<()> {
            let Some(g) = gpu() else { return Ok(()) };

            let hm = slab(8, 0.02);
            let m = crate::GpuMesh::upload(&g, &hm)?;
            let props = GasProperties {
                k: 0.5,
                cp: 1000.0,
                pr_t_model: PrtModel::KaysCrawford,
                ..GasProperties::default()
            };
            let mut e = Energy::new(&g, &m, replay_ctrl(), props)?;
            let p = crate::properties::Property::table(
                "regions/air/fluid/kappa",
                &[(250.0, 0.5), (500.0, 0.5)],
            )?;
            let Err(err) =
                e.set_conductivity_curve(&g, "regions/air/fluid/kappa", &p, hm.n_cells, hm.n_boundary_faces)
            else {
                panic!("a conductivity curve under KaysCrawford must be refused by name");
            };
            let msg = err.to_string();
            println!("refusal: {msg}");
            for what in ["KaysCrawford", "regions/air/fluid/kappa", "SPEC-LIT 100.10"] {
                assert!(msg.contains(what), "must name '{what}': {msg}");
            }
            Ok(())
        }
    }
}
