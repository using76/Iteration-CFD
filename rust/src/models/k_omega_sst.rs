// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! Menter k-omega SST - SPEC-LIT §6.3.
//!
//! Written from:
//!   Menter, *AIAA J.* 32 (1994) 1598-1605 - the model, F1, F2, the two
//!     coefficient sets, the cross-diffusion term
//!   Menter, Kuntz & Langtry, *Turbulence, Heat and Mass Transfer* 4 (2003)
//!     625-632 - the revision this file implements; see below
//!   Bradshaw, Ferriss & Atwell, *J. Fluid Mech.* 28 (1967) 593-616 - the
//!     `tau = a_1 k` observation the eddy-viscosity limiter encodes
//!   Wilcox, *Turbulence Modeling for CFD*, DCW Industries - the inner model
//!     SST reduces to at `F1 = 1`
//!   Launder & Spalding, *Comput. Methods Appl. Mech. Eng.* 3 (1974) 269-289 -
//!     the outer model it reduces to at `F1 = 0`, and the wall treatment,
//!     which is shared
//!   Tucker, *Applied Mathematical Modelling* 22 (1998) 293-305 - the wall
//!     distance `y` that both blending functions need
//!   Patankar, *Numerical Heat Transfer and Fluid Flow* (1980) §4.2 - the
//!     linearisation the cross-diffusion term is emitted through
//!   ofgpu `SPEC-LIT.md` §6.3, which tabulates every coefficient here, and
//!     §6.6 for the wall distance
//! No GPL-licensed source was consulted.
//!
//! # Which variant, and why it matters
//!
//! **The 2003 revision.** SPEC-LIT §6.3 asks for the choice to be stated
//! because the two published forms are not the same model. They differ in
//! exactly two places and this file takes the later one in both:
//!
//! | | 1994 | 2003, implemented here |
//! |---|---|---|
//! | `nu_t` denominator | vorticity magnitude `Omega` | strain rate `S` |
//! | `k` production | limited against the dissipation with a large factor | `min(G, c_1 beta* k omega)`, `c_1 = 10` |
//!
//! SPEC-LIT's own table writes `nu_t = a_1 k/max(a_1 omega, b_1 F_2 sqrt(S²))`
//! with `S² = 2|symm(grad U)|²` and `min(G, c_1 beta* k omega)` with
//! `c_1 = 10`, so following the specification *is* taking the 2003 form; this
//! note exists so that a reader comparing against the 1994 paper knows the
//! difference is deliberate.
//!
//! # What the model is
//!
//! ```text
//! nu_t = a_1 k / max( a_1 omega , b_1 F_2 sqrt(S²) )
//!
//! Dk/Dt   = ∇·((nu + blend(sigma_k) nu_t)∇k)
//!           + min(G, c_1 beta* k omega) - beta* k omega
//!
//! Dw/Dt   = ∇·((nu + blend(sigma_w) nu_t)∇omega)
//!           + blend(gamma) (G/nu_t) - blend(beta) omega²
//!           + 2 (1 - F_1) sigma_w2 (∇k·∇omega)/omega
//! ```
//!
//! with `blend(phi) = F_1 phi_1 + (1 - F_1) phi_2`.
//!
//! Set 1 is Wilcox k-omega, which behaves in a viscous sublayer and is
//! notoriously sensitive to the free-stream `omega`. Set 2 is the standard
//! k-epsilon transformed into `omega` variables, which is insensitive to the
//! free stream and wrong at a wall. `F_1` is one near a wall and zero away
//! from it, so each model is used where it is right.
//!
//! # Set 2 really is the transformed k-epsilon
//!
//! This is not a slogan; it is an identity between four numbers, and it is
//! worth writing down because it is what makes the blend meaningful rather
//! than a fit. Substituting `epsilon = beta* k omega` into
//!
//! ```text
//! dk/dt = -epsilon ,   d(epsilon)/dt = C_1 (eps/k) G - C_2 eps²/k
//! ```
//!
//! gives, for the homogeneous case,
//!
//! ```text
//! domega/dt = (C_1 - 1)(omega/k) G - beta*(C_2 - 1) omega²
//! ```
//!
//! so `gamma_2 = C_1 - 1` and `beta_2 = beta*(C_2 - 1)`. With Launder &
//! Spalding's `C_1 = 1.44`, `C_2 = 1.92` and `beta* = 0.09` those are
//! `0.44` and `0.0828` - precisely the two numbers SPEC-LIT §6.3 tabulates.
//! [`KOmegaSstCoeffs::k_epsilon_equivalent`] states the identity and
//! `tests::set_two_is_the_transformed_k_epsilon` pins it, and
//! `tests::forcing_f1_to_zero_reproduces_the_transformed_k_epsilon` measures
//! the consequence against an actual k-epsilon run.
//!
//! # Forcing `F_1`
//!
//! [`KOmegaSst::force_f1`] replaces the computed blending function with a
//! constant. It exists for the two tests SPEC-LIT §22 asks for - `F_1 = 1`
//! must reproduce k-omega and `F_1 = 0` the transformed k-epsilon - and those
//! are the real test of the blending, because they are the only ones that can
//! tell a blend of two correct models from a blend of two wrong ones. It is
//! not a modelling switch and no case dictionary reaches it.
//!
//! # Order of work in one `correct`
//!
//! `omega` then `k` then `nu_t`, as in `k_omega.rs`, with the blending
//! functions and the four blended coefficient fields rebuilt at the top from
//! the fields the previous iteration left. The one thing that is genuinely
//! lagged is `F_2` inside `nu_t`: it is formed before the two solves and used
//! after them, which is the same segregated lag `G` already carries.

use crate::device::{DevBuf, Gpu};
use crate::error::{Error, Result};
use crate::field::{GpuScalarField, GpuSurfaceScalarField};
// SPEC-LIT 139.6 (PAR-12): `correct_bc`/`correct_nut_bc` made the five
// non-test calls; the tests below still call the kernel directly.
#[allow(unused_imports)]
use crate::field_ops::{advance_time_levels, correct_boundary_conditions, set_field, FieldKernels};
use crate::fv::{fvc_div_surface, fvc_grad_scalar_scheme, fvm_sp, fvm_su, fvm_susp};
use crate::mesh::{GpuMesh, HostMesh};
use crate::solver::SolverPerformance;
use crate::turbulence::{
    add_buoyancy_to_k, add_buoyancy_to_omega_cell, bound_k, bound_omega, nut_boundary,
    strain_rate_mag, BuoyancyProduction, FlowState, MassWeighting, RasCore, TurbulenceControls,
};
use crate::wallfunctions::WallFunctionCoeffs;
use crate::{Scalar, Vec3};

mod kernels;
pub use kernels::SstKernels;
use kernels::{
    sst_blend_coeffs, sst_blending, sst_blending_rho, sst_k_sources, sst_nut,
    sst_omega_limited_production, sst_omega_sources, sst_production_by_nut, sst_sust_k,
    sst_sust_omega,
};

// ==========================================================================
//  Coefficients
// ==========================================================================

/// The twelve constants of SPEC-LIT §6.3.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KOmegaSstCoeffs {
    /// Set 1 - the inner, k-omega set.
    pub sigma_k1: Scalar,
    pub sigma_w1: Scalar,
    pub beta_1: Scalar,
    pub gamma_1: Scalar,

    /// Set 2 - the outer, transformed-k-epsilon set. `sigma_w2` is also the
    /// coefficient of the cross-diffusion term itself, and of the third branch
    /// of `arg1`; it is one constant doing three jobs and they must be the
    /// same number.
    pub sigma_k2: Scalar,
    pub sigma_w2: Scalar,
    pub beta_2: Scalar,
    pub gamma_2: Scalar,

    /// Common to both sets.
    pub beta_star: Scalar,
    /// Bradshaw's constant in the eddy-viscosity limiter.
    pub a1: Scalar,
    /// The `F_2` multiplier in the same limiter.
    pub b1: Scalar,
    /// The production limiter's factor on the local dissipation.
    pub c1: Scalar,
}

impl Default for KOmegaSstCoeffs {
    fn default() -> Self {
        Self {
            sigma_k1: 0.85,
            sigma_w1: 0.5,
            beta_1: 0.075,
            // The exact rational, as in `k_omega.rs`: this is Wilcox's 5/9 and
            // not a transcribed 0.5556.
            gamma_1: 5.0 / 9.0,

            sigma_k2: 1.0,
            sigma_w2: 0.856,
            beta_2: 0.0828,
            gamma_2: 0.44,

            beta_star: 0.09,
            a1: 0.31,
            b1: 1.0,
            c1: 10.0,
        }
    }
}

impl KOmegaSstCoeffs {
    /// The `(C_1, C_2)` of the k-epsilon model set 2 is the transform of.
    ///
    /// `gamma_2 = C_1 - 1` and `beta_2 = beta*(C_2 - 1)`, inverted. Returning
    /// the pair rather than asserting the identity means a case that overrides
    /// `beta_2` can be *asked* which k-epsilon it has just implied, which is
    /// more useful than being told it broke a rule.
    pub fn k_epsilon_equivalent(&self) -> (Scalar, Scalar) {
        (self.gamma_2 + 1.0, self.beta_2 / self.beta_star + 1.0)
    }

    /// The decay exponent `beta*/beta` these coefficients give homogeneous
    /// isotropic turbulence at a given `F_1`, the same quantity
    /// [`crate::models::KOmegaCoeffs::decay_exponent`] reports.
    ///
    /// At `F_1 = 1` it is `0.09/0.075 = 1.2`, Wilcox's; at `F_1 = 0` it is
    /// `0.09/0.0828 = 1.087`, which is `1/(C_2 - 1)` with `C_2 = 1.92` - the
    /// k-epsilon answer, as the transform requires.
    pub fn decay_exponent(&self, f1: Scalar) -> Scalar {
        let beta = f1 * self.beta_1 + (1.0 - f1) * self.beta_2;
        self.beta_star / beta
    }

    fn check(&self) -> Result<()> {
        for (name, v) in [
            ("betaStar", self.beta_star),
            ("beta1", self.beta_1),
            ("beta2", self.beta_2),
            ("a1", self.a1),
            ("sigmaW2", self.sigma_w2),
        ] {
            if !(v > 0.0) && v.is_finite() {
                return Err(Error::Config(format!(
                    "kOmegaSST: {name} = {v}; it divides or scales a positive \
                     quantity and must be positive"
                )));
            }
        }
        Ok(())
    }
}

// ==========================================================================
//  The rho-weighted form - SPEC-LIT §156 (DST-05)
// ==========================================================================

/// SST-sust's ambient state (156.9): `+ beta* rho omega_amb k_amb` in the `k`
/// equation and `+ blend(beta) rho omega_amb²` in the `omega` equation, both
/// explicit. With `k_amb = k_0` and `omega_amb = omega_0` the homogeneous
/// state is a fixed point (§156.4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SstSust {
    pub k_amb: Scalar,
    pub omega_amb: Scalar,
}

/// The settings the rho-weighted form reads (§156.3, §156.4). The default is
/// the tree's kinematic behaviour: the production limiter in the `k`
/// equation only, and no sustaining terms. A DUST case sets
/// `limit_omega_production`, which is TMR's SST-2003.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RhoSstOptions {
    /// `limitOmegaProduction`: (156.8)'s `min(P, 10 beta* rho omega k)` in
    /// the `omega` production as well.
    pub limit_omega_production: bool,
    /// SST-sust (156.9).
    pub sust: Option<SstSust>,
}

/// The density a rho-weighted correction is handed - SPEC-LIT §156.1.
///
/// The [`FlowState`] passed beside it must carry the MASS flux
/// `phi_m = rho_f phi` as its `phi` (the convective flux of (156.1)-(156.2),
/// the §86.3 contract), and `nu` is the laminar kinematic viscosity, so the
/// laminar diffusivity is `rho_f nu`. `phi_volume` is the volume flux the
/// dilatation `div u` of (156.3) is formed from.
pub struct SstDensity<'a> {
    /// `rho^n`, `rho^{n-1}`, `rho^{n-2}` per cell, `[n_cells]`: the `ddt`'s
    /// levels (§86.3). `rho` also multiplies every source.
    pub rho: &'a DevBuf<Scalar>,
    pub rho0: &'a DevBuf<Scalar>,
    pub rho00: &'a DevBuf<Scalar>,
    /// `rho_f` on every face: multiplies the face diffusivity.
    pub rho_face: &'a GpuSurfaceScalarField,
    /// The volume flux `u_f . S_f`.
    pub phi_volume: &'a GpuSurfaceScalarField,
}

// ==========================================================================
//  The model
// ==========================================================================

/// Menter k-omega SST, resident on the device.
pub struct KOmegaSst<'m> {
    core: RasCore<'m>,
    sst: SstKernels,
    fld: FieldKernels,
    coeffs: KOmegaSstCoeffs,

    k: GpuScalarField,
    omega: GpuScalarField,

    /// `[n_cells]` the wall distance of SPEC-LIT §6.6, copied in at
    /// construction. Owned rather than borrowed because it is computed once at
    /// setup and the model outlives the `WallDistance` that produced it.
    y: DevBuf<Scalar>,

    /// `[n_cells]` the two blending functions, and the four fields they blend
    /// the coefficient sets into.
    f1: DevBuf<Scalar>,
    f2: DevBuf<Scalar>,
    sigma_k: DevBuf<Scalar>,
    sigma_w: DevBuf<Scalar>,
    gamma_b: DevBuf<Scalar>,
    beta_b: DevBuf<Scalar>,

    /// `[n_cells]` `grad k` and `grad omega` - the cross-diffusion term and
    /// `arg1`'s third branch both need them, and they are the reason SST
    /// cannot be assembled from cell values alone.
    grad_k: DevBuf<Vec3>,
    grad_omega: DevBuf<Vec3>,

    /// `[n_cells]` the strain-rate magnitude `sqrt(S²)`, and the production
    /// per unit eddy viscosity `G/nu_t`.
    s: DevBuf<Scalar>,
    p: DevBuf<Scalar>,
    /// `[n_cells]` the limited production `min(G, c_1 beta* k omega)`.
    g_lim: DevBuf<Scalar>,

    f1_override: Option<Scalar>,

    /// SPEC-LIT §57: the hybrid length scale, when the case asked for one.
    ///
    /// **`None` is the whole of "the default is unmoved by construction".**
    /// With no hybrid attached, the code this field adds to `correct` is a
    /// single failed `if let`: not one kernel launch and not one
    /// floating-point operation changes, and `cuda/sst.cu` is byte-for-byte
    /// what it was. That is the same pattern §54.4's virtual temperature
    /// uses, and it is why "SST is unmoved" is provable from the diff rather
    /// than argued from a tolerance.
    des: Option<crate::models::des::DesLengthScale>,

    /// `[n_cells]` the Frobenius norm of the full velocity gradient, which
    /// (57.7)'s `r_d` reads. Allocated always (one buffer), written only
    /// when a hybrid is attached.
    grad_frob: DevBuf<Scalar>,

    /// SPEC-LIT §88: Langtry & Menter's transition model, when the case
    /// asked for one.
    ///
    /// **`None` is the whole of "the default is unmoved by construction",
    /// for a second time.** With no transition model attached the code this
    /// field adds to `correct` is three failed `if let`s - one in
    /// `update_blending`, one after `sstKSources`, one after `correct_nut` -
    /// and `cuda/sst.cu` is byte-for-byte what it was. Unlike the hybrid
    /// this costs not even a buffer: every allocation the transition model
    /// needs lives inside [`crate::models::transition::LangtryMenter`],
    /// which is not constructed.
    lm: Option<crate::models::transition::LangtryMenter>,

    /// SPEC-LIT §90: Menter, Smirnov, Liu & Avancha's one-equation `gamma`
    /// transition model (2015), when the case asked for one.
    ///
    /// **`None` is the whole of "the default is unmoved by construction",
    /// for a third time.** With no transition model attached the code this
    /// field adds to `correct` is four failed `if let`s - one in
    /// `update_blending`, one beside `k`'s and `omega`'s time-level
    /// rotation, one after `sstKSources`, one after `correct_nut` - and
    /// `cuda/sst.cu` is byte-for-byte what it was. Like LM's this costs not
    /// even a buffer: every allocation the model needs lives inside
    /// [`crate::models::menter_gamma::MenterGamma`], which is not
    /// constructed.
    gm: Option<crate::models::menter_gamma::MenterGamma>,

    /// SPEC-LIT §164: Menter & Egorov's scale-adaptive source, when the case
    /// asked for one. `None` is one failed `if let` in the omega equation's
    /// assembly and nothing else, as for the three attachments above.
    sas: Option<crate::models::sas::SasSource>,

    /// SPEC-LIT §156: what [`KOmegaSst::correct_rho`] reads. Nothing else
    /// does, so the kinematic [`KOmegaSst::correct`] is unmoved whatever it
    /// holds.
    rho_opts: RhoSstOptions,
    /// `[n_cells]` (86.4)'s `a_N rho + a_0 rho^0 + a_00 rho^00`, which a
    /// `bounded` scheme on a mass-weighted equation reads. Allocated always
    /// (one buffer, as `grad_frob`), written only by `correct_rho`.
    cont_ddt: DevBuf<Scalar>,
}

impl<'m> KOmegaSst<'m> {
    /// `wall_faces` carries the two independent face sets of SPEC-LIT §15.5,
    /// exactly as [`crate::models::KOmega::new`] does: which cells `omega`
    /// pins to the near-wall relation, from `omega`'s own patch types, and
    /// which faces `nu_t` gets a wall value on, from `nut`'s.
    ///
    /// `y` is the wall distance of SPEC-LIT §6.6 -
    /// [`crate::walldistance::wall_distance`] - and is copied, not borrowed.
    /// It must have `n_cells` entries; a model handed a shorter one would read
    /// off the end of it in every blending pass.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gpu: &Gpu,
        hm: &HostMesh,
        mesh: &'m GpuMesh,
        coeffs: KOmegaSstCoeffs,
        ctrl: TurbulenceControls,
        wall: WallFunctionCoeffs,
        wall_faces: &crate::field_setup::WallFaces,
        y: &DevBuf<Scalar>,
        roughness: &crate::field_setup::NutRoughness,
    ) -> Result<Self> {
        coeffs.check()?;

        if y.len() != mesh.n_cells {
            return Err(Error::Config(format!(
                "kOmegaSST: the wall distance has {} entries, the mesh has {} \
                 cells (SPEC-LIT 6.6)",
                y.len(),
                mesh.n_cells
            )));
        }

        let nc = mesh.n_cells.max(1);
        // The PAR-09 room (SPEC-LIT 139.6, PAR-12): the `fvc_` gradient
        // outputs are `n_local` long, because the gradient launchers expect
        // the room on a part; the kernels thread owned cells only, so the
        // room is admitted and never read. `y_own` stays at `n_cells` - the
        // wall distance is solved on the WHOLE mesh and split, and
        // `copy_field` threads exactly the owned cells.
        let nroom = mesh.n_local().max(1);
        let fld = FieldKernels::new(gpu)?;

        let mut y_own: DevBuf<Scalar> = gpu.zeros(nc)?;
        crate::field_ops::copy_field(gpu, &fld, &mut y_own, y, mesh.n_cells)?;

        Ok(Self {
            // Roughness comes from the case file, exactly as
            // [`crate::models::KOmega::new`] takes it. `NutRoughness::none`
            // is `Ks = 0`, which leaves every face smooth - SPEC-LIT §29.2's
            // `Ks -> 0` gate.
            core: RasCore::new(gpu, hm, mesh, ctrl, wall, wall_faces, roughness)?,
            sst: SstKernels::new(gpu)?,
            fld,
            coeffs,

            k: GpuScalarField::zeros(gpu, mesh, "k")?,
            omega: GpuScalarField::zeros(gpu, mesh, "omega")?,

            y: y_own,

            f1: gpu.zeros(nroom)?,
            f2: gpu.zeros(nroom)?,
            sigma_k: gpu.zeros(nroom)?,
            sigma_w: gpu.zeros(nroom)?,
            gamma_b: gpu.zeros(nroom)?,
            beta_b: gpu.zeros(nroom)?,

            grad_k: gpu.zeros(nroom)?,
            grad_omega: gpu.zeros(nroom)?,

            s: gpu.zeros(nroom)?,
            p: gpu.zeros(nroom)?,
            g_lim: gpu.zeros(nroom)?,

            f1_override: None,
            des: None,
            lm: None,
            gm: None,
            sas: None,
            grad_frob: gpu.zeros(nroom)?,
            rho_opts: RhoSstOptions::default(),
            cont_ddt: gpu.zeros(nc)?,
        })
    }

    // ---- accessors --------------------------------------------------------

    pub fn k(&self) -> &GpuScalarField {
        &self.k
    }
    pub fn k_mut(&mut self) -> &mut GpuScalarField {
        &mut self.k
    }
    pub fn omega(&self) -> &GpuScalarField {
        &self.omega
    }
    pub fn omega_mut(&mut self) -> &mut GpuScalarField {
        &mut self.omega
    }
    pub fn nut(&self) -> &GpuScalarField {
        &self.core.nut
    }
    pub fn nut_mut(&mut self) -> &mut GpuScalarField {
        &mut self.core.nut
    }
    /// `F_1`, the blending function: one in the inner layer, zero outside it.
    pub fn f1(&self) -> &DevBuf<Scalar> {
        &self.f1
    }
    /// `F_2`, which confines the eddy-viscosity limiter to a boundary layer.
    pub fn f2(&self) -> &DevBuf<Scalar> {
        &self.f2
    }
    /// The wall distance the model was built with.
    pub fn y(&self) -> &DevBuf<Scalar> {
        &self.y
    }
    pub fn coeffs(&self) -> &KOmegaSstCoeffs {
        &self.coeffs
    }

    /// `k`, `omega` and `nut`, named - see
    /// [`crate::models::KEpsilon::named_fields`] for why this is a method on
    /// the concrete model rather than a trait default.
    pub fn named_fields(&self) -> Vec<(&'static str, &GpuScalarField)> {
        let mut v = vec![("k", &self.k), ("omega", &self.omega), ("nut", &self.core.nut)];
        // SPEC-LIT §89.1: a transitional run's `0/` set is four fields, not
        // two, and a writer that emitted only `k` and `omega` would leave a
        // restart unable to reproduce the run it restarted from. The list
        // grows exactly when the model does.
        if let Some(lm) = &self.lm {
            v.extend(lm.named_fields());
        }
        // SPEC-LIT §91.1: a 2015-gamma run's `0/` set is four fields - the
        // one equation this model adds on top of `k` and `omega`. The list
        // grows exactly when the model does.
        if let Some(gm) = &self.gm {
            v.extend(gm.named_fields());
        }
        v
    }

    /// [`Self::named_fields`], mutable - for `0/` upload and `.mcr` restore.
    pub fn named_fields_mut(&mut self) -> Vec<(&'static str, &mut GpuScalarField)> {
        let Self { k, omega, core, lm, gm, .. } = self;
        let mut v = vec![
            ("k", k),
            ("omega", omega),
            ("nut", &mut core.nut),
        ];
        if let Some(lm) = lm {
            v.extend(lm.named_fields_mut());
        }
        if let Some(gm) = gm {
            v.extend(gm.named_fields_mut());
        }
        v
    }
    pub fn core(&self) -> &RasCore<'m> {
        &self.core
    }
    pub fn core_mut(&mut self) -> &mut RasCore<'m> {
        &mut self.core
    }

    /// `nu_t = 0` everywhere and nothing to put it back - what
    /// `RAS { turbulence off; }` and `simulationType laminar;` ask for.
    pub fn freeze_nut(&mut self, gpu: &Gpu) -> Result<()> {
        self.core.freeze_nut(gpu)
    }

    /// Attach SPEC-LIT §57's hybrid length scale. `None` - the default - is a
    /// pure SST run and costs one failed `if let` per outer iteration.
    pub fn set_des(&mut self, des: Option<crate::models::des::DesLengthScale>) {
        self.des = des;
    }

    /// Attach §88's transition model. `None` (the default) leaves this
    /// plain SST, bit for bit.
    ///
    /// Refused beside a hybrid: §88.9 says why, and it is not a modelling
    /// opinion but an arithmetic one - both stamp the same `sp` buffer after
    /// `sstKSources`, and the second one to run would multiply a dissipation
    /// the first had already replaced.
    pub fn set_transition(
        &mut self,
        lm: Option<crate::models::transition::LangtryMenter>,
    ) -> Result<()> {
        if lm.is_some() && self.des.is_some() {
            return Err(Error::Config(
                "kOmegaSSTLM and a DES hybrid cannot both be attached to one \
                 kOmegaSST (SPEC-LIT 88.9): both replace what `sstKSources` \
                 wrote into the k equation's `sp` - the hybrid with \
                 `beta* omega l_RANS/l_DES` (57.4) and the transition model \
                 with `min(max(gamma_eff, 0.1), 1) beta* omega` (88.13) - and \
                 whichever ran second would silently discard the other. \
                 Langtry & Menter publish no hybrid form and this solver will \
                 not invent one"
                    .to_string(),
            ));
        }
        if lm.is_some() && self.gm.is_some() {
            return Err(Error::Config(
                "kOmegaSSTLM and kOmegaSSTGamma cannot both be attached to one \
                 kOmegaSST (SPEC-LIT 90.9, the same buffer collision it \
                 records for the hybrid): both stamp what `sstKSources` wrote \
                 into the k equation's `g_lim` and `sp` - the gamma scaling \
                 and P_k^lim of (90.15) on top of the `gamma_eff` scaling \
                 (88.13) - and whichever ran second would silently discard \
                 the other. Neither paper publishes a two-transition-model \
                 form and this solver will not invent one"
                    .to_string(),
            ));
        }
        self.lm = lm;
        Ok(())
    }

    #[must_use]
    pub fn transition(&self) -> Option<&crate::models::transition::LangtryMenter> {
        self.lm.as_ref()
    }

    pub fn transition_mut(
        &mut self,
    ) -> Option<&mut crate::models::transition::LangtryMenter> {
        self.lm.as_mut()
    }

    /// Attach §90's one-equation `gamma` transition model. `None` (the
    /// default) leaves this plain SST, bit for bit.
    ///
    /// Refused beside a hybrid, for §90.9's arithmetic reason and not a
    /// modelling one: both replace what `sstKSources` wrote into the k
    /// equation's `sp` - the hybrid with `beta* omega l_RANS/l_DES` (57.4),
    /// this model with `max(gamma, 0.1) beta* omega` (90.15's companion,
    /// 90.14's `D~_k`) - and whichever ran second would silently discard
    /// the other. Refused beside [`Self::set_transition`]'s model too: two
    /// transition scalings on one background is the same collision twice.
    pub fn set_gamma_transition(
        &mut self,
        gm: Option<crate::models::menter_gamma::MenterGamma>,
    ) -> Result<()> {
        if gm.is_some() && self.des.is_some() {
            return Err(Error::Config(
                "kOmegaSSTGamma and a DES hybrid cannot both be attached to \
                 one kOmegaSST (SPEC-LIT 90.9): both replace what \
                 `sstKSources` wrote into the k equation's `sp` - the hybrid \
                 with `beta* omega l_RANS/l_DES` (57.4) and the gamma model \
                 with `max(gamma, 0.1) beta* omega` (90.14) - and whichever \
                 ran second would silently discard the other. Menter et al. \
                 publish no hybrid form and this solver will not invent one"
                    .to_string(),
            ));
        }
        if gm.is_some() && self.lm.is_some() {
            return Err(Error::Config(
                "kOmegaSSTGamma and kOmegaSSTLM cannot both be attached to \
                 one kOmegaSST (SPEC-LIT 90.9, the buffer collision it \
                 records for the hybrid): both stamp what `sstKSources` \
                 wrote into the k equation's `g_lim` and `sp` - the gamma \
                 scaling and P_k^lim of (90.15) on top of the `gamma_eff` \
                 scaling (88.13) - and whichever ran second would silently \
                 discard the other. Neither paper publishes a \
                 two-transition-model form and this solver will not invent \
                 one"
                    .to_string(),
            ));
        }
        self.gm = gm;
        Ok(())
    }

    /// §90's transition model, if one is attached - the fields a driver
    /// reports ride behind this, as [`Self::transition`]'s do.
    #[must_use]
    pub fn gamma_transition(
        &self,
    ) -> Option<&crate::models::menter_gamma::MenterGamma> {
        self.gm.as_ref()
    }

    pub fn gamma_transition_mut(
        &mut self,
    ) -> Option<&mut crate::models::menter_gamma::MenterGamma> {
        self.gm.as_mut()
    }

    #[must_use]
    pub fn des(&self) -> Option<&crate::models::des::DesLengthScale> {
        self.des.as_ref()
    }

    /// Attach §164's scale-adaptive source. `None` (the default) leaves this
    /// plain SST, bit for bit.
    ///
    /// Refused beside a hybrid length scale or a transition model: no
    /// published form combines them (§164.3). Refused too when a coefficient,
    /// or this model's own `beta/beta* - gamma`, makes the source undefined.
    pub fn set_sas(&mut self, sas: Option<crate::models::sas::SasSource>) -> Result<()> {
        if let Some(x) = &sas {
            let beside = if self.des.is_some() {
                Some("a hybrid length scale (SPEC-LIT 57)")
            } else if self.lm.is_some() {
                Some("the Langtry-Menter transition model (SPEC-LIT 88)")
            } else if self.gm.is_some() {
                Some("the gamma transition model (SPEC-LIT 90)")
            } else {
                None
            };
            if let Some(what) = beside {
                return Err(Error::Config(format!(
                    "kOmegaSSTSAS: the scale-adaptive source (SPEC-LIT 164) cannot be \
                     attached beside {what}"
                )));
            }
            x.coeffs().check(&self.coeffs)?;
        }
        self.sas = sas;
        Ok(())
    }

    /// §164's source, if one is attached.
    #[must_use]
    pub fn sas(&self) -> Option<&crate::models::sas::SasSource> {
        self.sas.as_ref()
    }

    pub fn sas_mut(&mut self) -> Option<&mut crate::models::sas::SasSource> {
        self.sas.as_mut()
    }

    // The per-cell inputs of §164's source, for the tests that evaluate its
    // host twin on them.
    #[cfg(test)]
    pub(crate) fn s(&self) -> &DevBuf<Scalar> {
        &self.s
    }
    #[cfg(test)]
    pub(crate) fn grad_k(&self) -> &DevBuf<Vec3> {
        &self.grad_k
    }
    #[cfg(test)]
    pub(crate) fn grad_omega(&self) -> &DevBuf<Vec3> {
        &self.grad_omega
    }
    #[cfg(test)]
    pub(crate) fn beta_b(&self) -> &DevBuf<Scalar> {
        &self.beta_b
    }
    #[cfg(test)]
    pub(crate) fn gamma_b(&self) -> &DevBuf<Scalar> {
        &self.gamma_b
    }

    /// Replace the computed `F_1` with a constant, or `None` to compute it.
    ///
    /// A test instrument, not a model switch - see the module header. `F_1`
    /// is still evaluated on every pass so that [`Self::f1`] would report the
    /// real value if the override were removed; only the copy the coefficients
    /// and the cross-diffusion term read is overwritten.
    pub fn force_f1(&mut self, f1: Option<Scalar>) {
        self.f1_override = f1;
    }

    /// Switch the buoyancy production `G_b` on - SPEC-LIT §17 and §30.2.
    ///
    /// See [`crate::models::KEpsilon::set_buoyancy`]. SST's `omega` equation
    /// takes it by the same production route k-omega does,
    /// `+ (gamma/nu_t) G_b`, but with `gamma` the per-cell blend `F1 gamma_1 +
    /// (1 - F1) gamma_2` rather than one constant - SPEC-LIT §6.3's `gamma_b`,
    /// the same field the shear production already reads.
    pub fn set_buoyancy(&mut self, b: BuoyancyProduction) -> Result<()> {
        b.validate()?;
        self.core.buoyancy = Some(b);
        Ok(())
    }

    /// The buoyancy production settings, if any.
    pub fn buoyancy(&self) -> Option<BuoyancyProduction> {
        self.core.buoyancy
    }

    // ---- set-up -----------------------------------------------------------

    /// SPEC-LIT §89.1/§91.1 (T20-TRB-02a D7): bound the attached transition
    /// model's fields and evaluate their boundaries -
    /// `LangtryMenter::initialise` or `MenterGamma::initialise` - without
    /// solving. `Ok(())` and no launch when neither is attached. The coupled
    /// wrapper calls this before [`Self::initialise`], the harness's order;
    /// [`Self::initialise`] does not call it, so every path that builds this
    /// model directly is unchanged.
    pub fn initialise_transition(&mut self, gpu: &Gpu) -> Result<()> {
        if let Some(lm) = self.lm.as_mut() {
            lm.initialise(gpu, self.core.mesh)?;
        }
        if let Some(gm) = self.gm.as_mut() {
            gm.initialise(gpu, self.core.mesh)?;
        }
        Ok(())
    }

    /// Bound the initial fields, evaluate their boundaries, build the blending
    /// functions and the first `nu_t`. Call once, after the initial fields are
    /// uploaded.
    pub fn initialise(&mut self, gpu: &Gpu, flow: &FlowState) -> Result<()> {
        let n = self.core.mesh.n_cells;
        let ctrl = self.core.ctrl;
        let nut_max = self.core.nut_max(flow.nu);

        bound_k(gpu, &self.core.turb, &mut self.k.f, ctrl.k_min, n)?;
        bound_omega(
            gpu,
            &self.core.turb,
            &mut self.omega.f,
            &self.k.f,
            nut_max,
            ctrl.omega_min,
            n,
        )?;

        self.core.correct_bc(gpu, &mut self.k)?;
        self.core.correct_bc(gpu, &mut self.omega)?;

        self.core.update_flow_derived(gpu, flow)?;
        self.update_blending(gpu, flow, None)?;
        self.correct_nut(gpu, flow)?;
        self.core.store_k_prev(gpu, &self.k.f)?;

        // SPEC-LIT 105.17 (T20-TS-02): the next `correct` is a first step
        // again - backward's Euler row (105.16). Host-only, no launch.
        self.core.restart_time_steps();
        Ok(())
    }

    /// `S`, `G/nu_t`, `grad k`, `grad omega`, `F_1`, `F_2` and the four
    /// blended coefficient fields.
    ///
    /// Assumes `grad U` is current, which is [`RasCore::update_flow_derived`]'s
    /// job; everything else here is rebuilt from scratch.
    fn update_blending(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
        rho: Option<&DevBuf<Scalar>>,
    ) -> Result<()> {
        let n = self.core.mesh.n_cells;
        let c = self.coeffs;
        let grad_scheme = self.core.ctrl.grad_scheme;

        strain_rate_mag(gpu, &self.core.turb, &mut self.s, &self.core.grad_u, n)?;
        sst_production_by_nut(gpu, &self.sst, &mut self.p, &self.core.grad_u, n)?;

        fvc_grad_scalar_scheme(
            gpu,
            &self.core.fv,
            &mut self.grad_k,
            &self.k,
            self.core.mesh,
            grad_scheme,
        )?;
        fvc_grad_scalar_scheme(
            gpu,
            &self.core.fv,
            &mut self.grad_omega,
            &self.omega,
            self.core.mesh,
            grad_scheme,
        )?;

        match rho {
            None => sst_blending(
                gpu,
                &self.sst,
                &mut self.f1,
                &mut self.f2,
                &self.k.f,
                &self.omega.f,
                &self.grad_k,
                &self.grad_omega,
                &self.y,
                flow.nu,
                c.beta_star,
                c.sigma_w2,
                n,
            )?,
            // (156.5): the density in CD_kw and in arg1's third branch.
            Some(r) => sst_blending_rho(
                gpu,
                &self.sst,
                &mut self.f1,
                &mut self.f2,
                &self.k.f,
                &self.omega.f,
                &self.grad_k,
                &self.grad_omega,
                &self.y,
                r,
                flow.nu,
                c.beta_star,
                c.sigma_w2,
                n,
            )?,
        }

        if let Some(v) = self.f1_override {
            set_field(gpu, &self.fld, &mut self.f1, v, n)?;
        }

        // SPEC-LIT §88.6: the transition model's eight closed forms, then
        // `F_1 <- max(F_1, F_3)`. HERE and not later, because
        // `sst_blend_coeffs` below builds the four blended coefficient
        // fields from `F_1`, and F_3 exists precisely to keep a laminar
        // boundary layer on the k-omega branch - stamping after the blend
        // would raise a number nothing reads.
        //
        // With no transition model attached this is one failed `if let`.
        if self.lm.is_some() {
            let Self { lm, core, k, omega, s, f1, .. } = self;
            let lm = lm.as_mut().expect("checked just above");
            lm.update_fields(
                gpu,
                &core.turb,
                &k.f,
                &omega.f,
                s,
                flow.u,
                &core.grad_u,
                flow.nu,
                n,
            )?;
            lm.stamp_f1(gpu, f1, n)?;
        }

        // SPEC-LIT §90.6: the 2015 model's closed forms, then
        // `F_1 <- max(F_1, F_3)`, then THE PRODUCTION REPLACEMENT - the
        // Kato-Launder `nu_t S Omega` written over BOTH production buffers,
        // `core.g` (what the k equation reads) and `p` (what the omega
        // equation reads per unit nu_t). HERE, between the LM hook and
        // `sst_blend_coeffs`, for three ordering reasons, any one of which
        // alone would decide it: `p` was formed by `sst_production_by_nut`
        // a few lines above and `core.g` in `update_flow_derived`, so both
        // exist to be replaced; the wall functions overwrite `core.g` in
        // wall cells below - which then STAYS the wall-function value,
        // exactly as for plain SST - so a stamp after them would be
        // silently discarded there; and the omega equation assembles after
        // this and reads `p`, so a stamp after it would never be seen.
        // SST's own production limiter is NOT applied here: `sstKSources`
        // limits whatever it is handed, and it is handed this (§90.6).
        //
        // With no transition model attached this is one failed `if let`.
        if self.gm.is_some() {
            let Self { gm, core, k, omega, s, f1, p, .. } = self;
            let gm = gm.as_mut().expect("checked just above");
            gm.update_fields(gpu, &core.turb, &k.f, &omega.f, s, &core.grad_u, flow.nu, n)?;
            gm.stamp_f1(gpu, f1, n)?;
            gm.stamp_production(gpu, &mut core.g, p, &core.nut.f, s, n)?;
        }

        sst_blend_coeffs(
            gpu,
            &self.sst,
            &mut self.sigma_k,
            &mut self.sigma_w,
            &mut self.gamma_b,
            &mut self.beta_b,
            &self.f1,
            &c,
            n,
        )?;

        Ok(())
    }

    // ---- one outer iteration ---------------------------------------------

    /// Solve `omega`, then `k`, then update `nu_t`.
    ///
    /// Returns `(omega, k)` performance in that order, matching
    /// [`crate::models::KOmega::correct`] so that a driver prints the same two
    /// columns whichever model it runs.
    pub fn correct(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
    ) -> Result<(SolverPerformance, SolverPerformance)> {
        self.correct_buoyant(gpu, flow, None)
    }

    /// [`KOmegaSst::correct`] with the temperature the buoyancy production is
    /// built from - SPEC-LIT §17 and §30.2.
    ///
    /// `t` is read, never written, and is ignored unless
    /// [`KOmegaSst::set_buoyancy`] has been called with a non-zero gravity.
    pub fn correct_buoyant(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
        t: Option<&GpuScalarField>,
    ) -> Result<(SolverPerformance, SolverPerformance)> {
        self.correct_impl(gpu, flow, t, None)
    }

    /// The settings [`KOmegaSst::correct_rho`] reads - SPEC-LIT §156.3-§156.4.
    pub fn set_rho_options(&mut self, opts: RhoSstOptions) -> Result<()> {
        if let Some(s) = opts.sust {
            let ok = |v: Scalar| v.is_finite() && v > 0.0;
            if !ok(s.k_amb) || !ok(s.omega_amb) {
                return Err(Error::Config(format!(
                    "kOmegaSST sust: k_amb = {} and omega_amb = {} must both be \
                     finite and positive (SPEC-LIT 156.4)",
                    s.k_amb, s.omega_amb
                )));
            }
        }
        self.rho_opts = opts;
        Ok(())
    }

    pub fn rho_options(&self) -> RhoSstOptions {
        self.rho_opts
    }

    /// `[n_cells]` the `k` equation's explicit production as the last
    /// correction assembled it: `min(G, c_1 beta* k omega)`, times `rho` and
    /// with SST-sust's term under [`KOmegaSst::correct_rho`].
    pub fn k_production(&self) -> &DevBuf<Scalar> {
        &self.g_lim
    }

    /// One outer iteration of the rho-weighted SST-2003 - SPEC-LIT §156,
    /// (156.1)-(156.9):
    ///
    /// ```text
    /// ddt(rho, k) + div(phi_m, k) - laplacian(rho_f (nu + sigma_k nu_t), k)
    ///     = rho min(G, c_1 beta* k omega) - rho beta* omega k - (2/3) rho k div u
    /// ddt(rho, w) + div(phi_m, w) - laplacian(rho_f (nu + sigma_w nu_t), w)
    ///     = rho blend(gamma) P - rho blend(beta) w² + rho cross-diffusion
    /// ```
    ///
    /// `nu_t` stays the kinematic `a_1 k/max(a_1 omega, S F_2)`, so
    /// `mu_t = rho nu_t` is (156.4). The sources are the kinematic kernels'
    /// multiplied by `rho` cell by cell after the limiter and SST-sust terms
    /// are added, and the dilatation term keeps the kinematic structure (a
    /// Susp of the `k` equation, outside the limiter): §156.7.
    /// With every density `1`, `phi_volume` the same flux and the default
    /// [`RhoSstOptions`], this is [`KOmegaSst::correct`] bit for bit.
    ///
    /// Refused by name: buoyancy production, a hybrid length scale, the two
    /// transition models and the scale-adaptive source (each is a kinematic stamp this form does not
    /// weight), and `localEuler` (refused by `Ddt::add_rho`, §86.7).
    pub fn correct_rho(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
        dens: &SstDensity<'_>,
    ) -> Result<(SolverPerformance, SolverPerformance)> {
        let refuse = |what: &str| {
            Err(Error::Config(format!(
                "kOmegaSST: the rho-weighted form (SPEC-LIT 156) does not carry {what}; \
                 it is a kinematic stamp this form does not weight by rho. \
                 Alternative: the kinematic form, or a case without it."
            )))
        };
        if self.core.buoyancy.map(|b| b.is_active()).unwrap_or(false) {
            return refuse("buoyancy production (SPEC-LIT 17)");
        }
        if self.des.is_some() {
            return refuse("a hybrid length scale (SPEC-LIT 57)");
        }
        if self.lm.is_some() {
            return refuse("the Langtry-Menter transition model (SPEC-LIT 88)");
        }
        if self.gm.is_some() {
            return refuse("the gamma transition model (SPEC-LIT 90)");
        }
        if self.sas.is_some() {
            return refuse("the scale-adaptive source (SPEC-LIT 164)");
        }
        // SPEC-LIT 139.6 (PAR-12): `rho` and the mass flux have no halo - the
        // exchange moves scalars and labels, not the density triple or the
        // rho-weighted equation's face density.
        if self.core.has_exchange() {
            return Err(Error::Config(
                "distflow: the rho-weighted SST form (SPEC-LIT 156) has no \
                 exchange - its rho triple and mass flux have no halo on the \
                 turbulence path yet (PAR-12); run the kinematic form, or the \
                 model serial"
                    .to_string(),
            ));
        }

        let m = self.core.mesh;
        let (n, nif, nbf) = (m.n_cells, m.n_internal_faces, m.n_boundary_faces);
        let len = |what: &str, got: usize, want: usize| -> Result<()> {
            if got == want {
                Ok(())
            } else {
                Err(Error::Config(format!(
                    "kOmegaSST rho form: `{what}` has {got} entries, expected {want}"
                )))
            }
        };
        len("rho", dens.rho.len(), n)?;
        len("rho0", dens.rho0.len(), n)?;
        len("rho00", dens.rho00.len(), n)?;
        len("rho_face (internal)", dens.rho_face.f.len(), nif)?;
        len("rho_face (boundary)", dens.rho_face.bf.len(), nbf)?;
        len("phi_volume (internal)", dens.phi_volume.f.len(), nif)?;
        len("phi_volume (boundary)", dens.phi_volume.bf.len(), nbf)?;

        self.correct_impl(gpu, flow, None, Some(dens))
    }

    fn correct_impl(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
        t: Option<&GpuScalarField>,
        // SPEC-LIT §156. `None` is every line of this function as it stood
        // before §156: each use below is one failed `if let` or the `None`
        // arm of a `match` that is the old line verbatim.
        dens: Option<&SstDensity<'_>>,
    ) -> Result<(SolverPerformance, SolverPerformance)> {
        let n = self.core.mesh.n_cells;
        let ctrl = self.core.ctrl;
        let wall = self.core.wall;
        let c = self.coeffs;
        let nu = flow.nu;
        let nut_max = self.core.nut_max(nu);

        self.core.store_k_prev(gpu, &self.k.f)?;
        // psi^{n-2} <- psi^{n-1} <- psi, once per step (SPEC-LIT 13.3), the
        // same rotation and the same caveat as `k_omega.rs`; the counter opens
        // through `RasCore::open_time_step` below (105.16, T20-TS-02).
        advance_time_levels(gpu, &self.core.fld, &mut self.k)?;
        advance_time_levels(gpu, &self.core.fld, &mut self.omega)?;
        // §88.5: all four equations see the same time levels, so the
        // transition model's two rotate here beside k and omega rather than
        // inside its own solve - where they would be one step behind.
        if let Some(lm) = &mut self.lm {
            lm.advance_time_levels(gpu)?;
        }
        // §90.5: `gamma`'s single time level rotates here beside `k`'s and
        // `omega`'s, so all three equations see the same time levels - the
        // same reason LM's two rotate here.
        if let Some(gm) = &mut self.gm {
            gm.advance_time_levels(gpu)?;
        }
        self.core.open_time_step(ctrl.delta_t);

        self.core.update_flow_derived(gpu, flow)?;
        // §156.1: `update_flow_derived` formed `div u` from `flow.phi`, which
        // in the rho form is the MASS flux; (156.3)'s dilatation is the
        // velocity divergence, so it is re-formed from the volume flux. Then
        // (86.4)'s continuity coefficient for a `bounded` scheme.
        if let Some(d) = dens {
            let mesh = self.core.mesh;
            fvc_div_surface(gpu, &self.core.fv, &mut self.core.div_u, d.phi_volume, mesh)?;
            if n > 0 {
                let core = &self.core;
                core.ddt.rho_continuity(gpu, &mut self.cont_ddt, mesh, d.rho, d.rho0, d.rho00)?;
            }
        }
        self.update_blending(gpu, flow, dens.map(|d| d.rho))?;

        // G_b = (nu_t/Pr_t) g.grad(T)/T and its C_3 (SPEC-LIT 17), from the
        // same PREVIOUS nu_t the shear production G uses - identical to
        // k-epsilon's and k-omega's placement.
        let buoyant = match t {
            Some(tf) => self.core.update_buoyancy_production(gpu, tf, flow.u)?,
            None => false,
        };

        // Wall functions: nu_t on the wall faces from the current k, then
        // omega and G in the wall-adjacent cells. Identical to k-omega's - SST
        // changes the transport equations, not the near-wall relation.
        self.core.wd.update_nut(
            gpu,
            &mut self.core.nut.bf,
            &self.k.f,
            flow.u,
            self.core.mesh,
            &wall,
            nu,
            ctrl.k_min,
        )?;
        self.core.wd.update_omega(
            gpu,
            &mut self.omega.f,
            &mut self.core.g,
            &self.k.f,
            flow.u,
            &self.core.nut.bf,
            self.core.mesh,
            &wall,
            nu,
            ctrl.k_min,
        )?;

        // ---- omega -------------------------------------------------------
        match dens {
            None => self.core.assemble_transport_blended(
                gpu,
                flow,
                &self.omega,
                ctrl.eps_conv(),
                &self.sigma_w,
            )?,
            Some(d) => {
                let mass = MassWeighting {
                    rho: d.rho,
                    rho0: d.rho0,
                    rho00: d.rho00,
                    rho_face: d.rho_face,
                    cont_ddt: &self.cont_ddt,
                };
                self.core.assemble_transport_blended_mass_weighted(
                    gpu,
                    flow,
                    &self.omega,
                    ctrl.eps_conv(),
                    &self.sigma_w,
                    &mass,
                )?;
            }
        }

        // `P` rather than the wall-corrected `G/nu_t`: in a wall-adjacent cell
        // `constrain_wall_cells` replaces the whole row with the near-wall
        // relation, so whatever source was assembled there is discarded. Away
        // from a wall the two are the same number.
        sst_omega_sources(
            gpu,
            &self.sst,
            &mut self.core.su,
            &mut self.core.sp,
            &mut self.core.susp,
            &self.p,
            &self.omega.f,
            &self.grad_k,
            &self.grad_omega,
            &self.f1,
            &self.gamma_b,
            &self.beta_b,
            c.sigma_w2,
            n,
        )?;

        // + (gamma_b/nu_t) G_b, split by sign, ACCUMULATED into what
        // `sst_omega_sources` just wrote (SPEC-LIT 17, 30.2). `gamma_b` is the
        // SAME per-cell blend the shear production reads - not the k-omega
        // constant - because SST's omega equation has no single `gamma`
        // either. Unstable branch only unless the case asked for both,
        // matching k-epsilon and k-omega.
        if buoyant {
            let stable = self
                .core
                .buoyancy
                .map(|b| b.epsilon_stable_branch)
                .unwrap_or(false);
            let nut_min = 1e-30 as Scalar;
            let RasCore { turb, su, sp, gb, nut, .. } = &mut self.core;
            add_buoyancy_to_omega_cell(
                gpu,
                turb,
                su,
                sp,
                gb,
                &nut.f,
                &self.omega.f,
                &self.gamma_b,
                nut_min,
                stable,
                n,
            )?;
        }

        // §164.2: `+ Q_SAS` where it is positive, ACCUMULATED into the same
        // `su`, from the start-of-step values `sst_omega_sources` read. A
        // wall-adjacent row is replaced afterwards, this source with it.
        // With none attached this is one failed `if let`.
        if let Some(sas) = &mut self.sas {
            sas.update_u2(gpu, self.core.mesh, &self.core.grad_u)?;
            sas.add_source(
                gpu,
                &mut self.core.su,
                &self.k.f,
                &self.omega.f,
                &self.grad_k,
                &self.grad_omega,
                &self.s,
                &self.beta_b,
                &self.gamma_b,
                c.beta_star,
                n,
            )?;
        }

        // §156.3-§156.4: the omega-side limiter and SST-sust's term, then
        // every omega source times rho. Per unit density until the multiply,
        // which is exact at rho == 1.
        if let Some(d) = dens {
            if self.rho_opts.limit_omega_production {
                sst_omega_limited_production(
                    gpu,
                    &self.sst,
                    &mut self.core.su,
                    &self.core.g,
                    &self.core.nut.f,
                    &self.k.f,
                    &self.omega.f,
                    &self.gamma_b,
                    c.beta_star,
                    c.c1,
                    n,
                )?;
            }
            if let Some(s) = self.rho_opts.sust {
                sst_sust_omega(gpu, &self.sst, &mut self.core.su, &self.beta_b, s.omega_amb, n)?;
            }
            let fld = &self.fld;
            crate::field_ops::multiply_field(gpu, fld, &mut self.core.su, d.rho, n)?;
            crate::field_ops::multiply_field(gpu, fld, &mut self.core.sp, d.rho, n)?;
            crate::field_ops::multiply_field(gpu, fld, &mut self.core.susp, d.rho, n)?;
        }

        fvm_su(gpu, &self.core.fv, &mut self.core.a, self.core.mesh, &self.core.su, 1.0)?;
        fvm_sp(gpu, &self.core.fv, &mut self.core.a, self.core.mesh, &self.core.sp, 1.0)?;
        fvm_susp(
            gpu,
            &self.core.fv,
            &mut self.core.a,
            self.core.mesh,
            &self.core.susp,
            &self.omega.f,
            1.0,
        )?;

        let sc = ctrl.epsilon_solver;
        let w_perf = self
            .core
            .solve_equation(gpu, &mut self.omega, ctrl.eps_relax, &sc, true)?;

        bound_omega(
            gpu,
            &self.core.turb,
            &mut self.omega.f,
            &self.k.f,
            nut_max,
            ctrl.omega_min,
            n,
        )?;
        self.core.correct_bc(gpu, &mut self.omega)?;

        // ---- k -----------------------------------------------------------
        match dens {
            None => self.core.assemble_transport_blended(
                gpu,
                flow,
                &self.k,
                ctrl.k_conv(),
                &self.sigma_k,
            )?,
            Some(d) => {
                let mass = MassWeighting {
                    rho: d.rho,
                    rho0: d.rho0,
                    rho00: d.rho00,
                    rho_face: d.rho_face,
                    cont_ddt: &self.cont_ddt,
                };
                self.core.assemble_transport_blended_mass_weighted(
                    gpu,
                    flow,
                    &self.k,
                    ctrl.k_conv(),
                    &self.sigma_k,
                    &mass,
                )?;
            }
        }

        sst_k_sources(
            gpu,
            &self.sst,
            &mut self.g_lim,
            &mut self.core.sp,
            &mut self.core.susp,
            &self.core.g,
            &self.k.f,
            &self.omega.f,
            &self.core.div_u,
            c.beta_star,
            c.c1,
            n,
        )?;

        // SPEC-LIT §57.1/(57.4): a hybrid OVERWRITES the `sp` that
        // `sstKSources` has just written, with
        // `beta* omega (l_RANS/l_DES)`. `cuda/sst.cu` is untouched, and with
        // no hybrid attached this is one failed `if let` - not one kernel
        // launch and not one arithmetic operation is added to a pure SST run
        // (§57.7).
        //
        // The ratio form rather than `sqrt(k)/l_DES` is what makes RANS mode
        // reproduce `beta* omega` BIT FOR BIT: multiplication by an exact
        // `1.0` is exact in IEEE-754, and two roundings through a square root
        // are not.
        if self.des.is_some() {
            crate::turbulence::grad_frobenius(
                gpu,
                &self.core.turb,
                &mut self.grad_frob,
                &self.core.grad_u,
                n,
            )?;
            let Self { des, core, k, omega, f1, grad_frob, .. } = self;
            let des = des.as_mut().expect("checked just above");
            des.update_sst(
                gpu,
                &k.f,
                &omega.f,
                f1,
                &core.nut.f,
                grad_frob,
                flow.nu,
                c.beta_star,
                n,
            )?;
            des.stamp_sst_k_sink(gpu, &mut core.sp, &omega.f, c.beta_star, n)?;
        }

        // SPEC-LIT §88.6/(88.13): `P_k <- gamma_eff P_k` and
        // `D_k <- min(max(gamma_eff, 0.1), 1) D_k`, stamped over what
        // `sstKSources` has just written. `cuda/sst.cu` is untouched, and
        // with no transition model attached this is one failed `if let`.
        //
        // `gamma_eff` is the value `update_blending` formed at the top of
        // this same `correct`, from the PREVIOUS iteration's `gamma` - the
        // same one-iteration lag `F_2` already carries inside `nu_t`, and
        // §88.6 names it rather than leaving it to be discovered.
        if let Some(lm) = &self.lm {
            lm.stamp_k_sources(gpu, &mut self.g_lim, &mut self.core.sp, n)?;
        }

        // SPEC-LIT §90.6, (90.14)-(90.16): `g_lim <- gamma g_lim + P_k^lim`
        // - (90.13)'s `gamma P_k` applied to the LIMITED production, plus
        // the page's additional term - and `sp <- max(gamma, 0.1) sp`,
        // which is (90.14). Stamped over what `sstKSources` has just
        // written, and over the hybrid's and LM's stamps if they ran: the
        // limiter has already been applied to the Kato-Launder `G` this
        // model replaced in `update_blending`, which is why the stamp sits
        // HERE and not before `sstKSources`.
        //
        // `gamma` is the value `update_blending` formed at the top of this
        // same `correct`, from the PREVIOUS iteration's `gamma` - §88.6's
        // one-iteration lag, named there and deliberate for the same
        // reasons, §81 forbidding the alternative. `cuda/sst.cu` is
        // untouched, and with no transition model attached this is one
        // failed `if let`.
        if self.gm.is_some() {
            let Self { gm, g_lim, core, s, .. } = self;
            let gm = gm.as_ref().expect("checked just above");
            let (sp, nut) = (&mut core.sp, &core.nut.f);
            gm.stamp_k_sources(gpu, g_lim, sp, nut, s, nu, n)?;
        }

        // §156.4 then (156.1): SST-sust's k term, then every k source times
        // rho - `rho min(G, c_1 beta* k omega)`, `rho beta* omega` and the
        // dilatation Susp `(2/3) rho div u`. Exact at rho == 1.
        if let Some(d) = dens {
            if let Some(s) = self.rho_opts.sust {
                sst_sust_k(gpu, &self.sst, &mut self.g_lim, c.beta_star, s.k_amb, s.omega_amb, n)?;
            }
            let fld = &self.fld;
            crate::field_ops::multiply_field(gpu, fld, &mut self.g_lim, d.rho, n)?;
            crate::field_ops::multiply_field(gpu, fld, &mut self.core.sp, d.rho, n)?;
            crate::field_ops::multiply_field(gpu, fld, &mut self.core.susp, d.rho, n)?;
        }

        fvm_su(gpu, &self.core.fv, &mut self.core.a, self.core.mesh, &self.g_lim, 1.0)?;

        // + G_b, both signs (SPEC-LIT 17) - the same route into `k` every
        // model here uses, unrelated to which equation carries the
        // dissipation.
        if buoyant {
            {
                let RasCore { turb, su, sp, gb, .. } = &mut self.core;
                add_buoyancy_to_k(gpu, turb, su, sp, gb, &self.k.f, ctrl.k_min, n)?;
            }
            fvm_su(gpu, &self.core.fv, &mut self.core.a, self.core.mesh, &self.core.su, 1.0)?;
        }

        fvm_sp(gpu, &self.core.fv, &mut self.core.a, self.core.mesh, &self.core.sp, 1.0)?;
        fvm_susp(
            gpu,
            &self.core.fv,
            &mut self.core.a,
            self.core.mesh,
            &self.core.susp,
            &self.k.f,
            1.0,
        )?;

        let sc = ctrl.k_solver;
        let k_perf = self
            .core
            .solve_equation(gpu, &mut self.k, ctrl.k_relax, &sc, false)?;

        bound_k(gpu, &self.core.turb, &mut self.k.f, ctrl.k_min, n)?;
        self.core.correct_bc(gpu, &mut self.k)?;

        self.correct_nut(gpu, flow)?;

        // SPEC-LIT §88.5: gamma then Re_theta~, LAST, through the same
        // `RasCore` the other two equations just used - so they see the
        // `nu_t` this iteration produced rather than the one it started
        // from. Their solver performance is not returned: `correct`'s
        // signature is §6.3's and belongs to the two equations SST owns.
        // `transition()` carries the fields a driver wants to report.
        if self.lm.is_some() {
            let Self { lm, core, s, .. } = self;
            let lm = lm.as_mut().expect("checked just above");
            lm.solve(gpu, core, flow, s)?;
        }
        // §90.5: `gamma` LAST, after `correct_nut`, through the same
        // `RasCore` the other two equations just used - so it sees the
        // `nu_t` this iteration produced rather than the one it started
        // from. Its solver performance is not returned: `correct`'s
        // signature is §6.3's and belongs to the two equations SST owns;
        // `gamma_transition()` carries the field a driver wants to report.
        if self.gm.is_some() {
            let Self { gm, core, s, .. } = self;
            let gm = gm.as_mut().expect("checked just above");
            gm.solve(gpu, core, flow, s)?;
        }

        Ok((w_perf, k_perf))
    }

    /// `nu_t = a_1 k/max(a_1 omega, b_1 F_2 S)`, its boundary values, and the
    /// wall-function override.
    pub fn correct_nut(&mut self, gpu: &Gpu, flow: &FlowState) -> Result<()> {
        let n = self.core.mesh.n_cells;
        let ctrl = self.core.ctrl;
        let wall = self.core.wall;
        let c = self.coeffs;
        let nut_max = self.core.nut_max(flow.nu);

        sst_nut(
            gpu,
            &self.sst,
            &mut self.core.nut.f,
            &self.k.f,
            &self.omega.f,
            &self.f2,
            &self.s,
            c.a1,
            c.b1,
            nut_max,
            n,
        )?;

        self.core.correct_nut_bc(gpu)?;
        nut_boundary(gpu, &self.core.turb, &mut self.core.nut, self.core.mesh)?;
        self.core.wd.update_nut(
            gpu,
            &mut self.core.nut.bf,
            &self.k.f,
            flow.u,
            self.core.mesh,
            &wall,
            flow.nu,
            ctrl.k_min,
        )?;

        Ok(())
    }

    /// `max|Δk|/max|k|` since the last call to `correct`.
    pub fn convergence_measure(&mut self, gpu: &Gpu) -> Result<Scalar> {
        let k = &self.k.f;
        self.core.convergence_measure(gpu, k)
    }
}

// ==========================================================================
//  The decomposed seams - SPEC-LIT 139.6 (PAR-12)
// ==========================================================================

impl<'m> KOmegaSst<'m> {
    /// The wall distance the model was built with - what a decomposed driver
    /// needs to check its part's `y` against the whole mesh's (SPEC-LIT
    /// 139.6's gate): computed ON THE WHOLE MESH and split by `global_cell`,
    /// never solved on a part.
    pub fn wall_distance(&self) -> &DevBuf<Scalar> {
        &self.y
    }

    /// Set the exchange a decomposed SST runs through - the scalar halos of
    /// `k`, `omega` and `nut`, the wall-cell constraint across the cut, the
    /// processor faces' blended diffusivity and the world's convergence
    /// maxima. `None` leaves every serial call launch for launch.
    ///
    /// Refused ([`Error::Config`], starting `distflow: `, `Some` only, before
    /// delegating to [`RasCore::set_exchange`]) when an `f1` override, a
    /// hybrid length scale, either transition model or the scale-adaptive
    /// source is attached: each
    /// stamps fields or sources this core's seams do not carry across the
    /// cut. The rest of the refusal table is [`RasCore::set_exchange`]'s.
    pub fn set_exchange(
        &mut self,
        gpu: &Gpu,
        hm: &HostMesh,
        x: Option<Box<dyn crate::distflow::FlowExchange + 'm>>,
    ) -> Result<()> {
        if x.is_some()
            && (self.f1_override.is_some()
                || self.des.is_some()
                || self.lm.is_some()
                || self.gm.is_some()
                || self.sas.is_some())
        {
            return Err(Error::Config(
                "distflow: a decomposed KOmegaSst with an f1 override, a \
                 hybrid length scale, a transition model or the \
                 scale-adaptive source (SPEC-LIT 164) attached is not \
                 routed by PAR-12 - detach it and set the exchange, or run \
                 the model serial"
                    .to_string(),
            ));
        }
        self.core.set_exchange(gpu, hm, x)
    }

    /// Set where `k` and `omega` are solved - the part's SPMD Krylov behind
    /// [`crate::momentum::ComponentRoute`]; `None` keeps the rank-local
    /// [`crate::solver::solve`], launch for launch.
    pub fn set_route(&mut self, route: Option<Box<dyn crate::momentum::ComponentRoute + 'm>>) {
        self.core.set_route(route)
    }

    /// True when a decomposed run's exchange is set.
    pub fn has_exchange(&self) -> bool {
        self.core.has_exchange()
    }
}

// ==========================================================================
//  Tests
// ==========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{GpuSurfaceScalarField, GpuVectorField};
    use crate::models::{KEpsilon, KEpsilonCoeffs, KOmega, KOmegaCoeffs};

    fn gpu() -> Option<Gpu> {
        Gpu::new(0).ok()
    }

    /// A closed box, `nz = 1` so that the `empty` patches `box_mesh` puts on
    /// `zmin`/`zmax` describe a genuine two-dimensional case.
    ///
    /// That matters here and it did not for `k_omega.rs`. An `empty` face
    /// contributes nothing to a surface integral, so on a mesh several cells
    /// deep with `empty` ends the Green-Gauss gradient of even a UNIFORM field
    /// comes out at `psi/h` in the through-plane direction - the internal face
    /// on one side has nothing on the other side to cancel it. SST reads
    /// `grad k` and `grad omega` where the two-equation models do not, so it
    /// is the first model in this crate that can tell a closed mesh from an
    /// unclosed one, and a test mesh that is not closed would put a spurious
    /// cross-diffusion term into every cell.
    fn quiet_box() -> HostMesh {
        let (mut m, points, faces) =
            crate::mesh::topology::tests::box_mesh([4, 4, 1], Vec3::new(0.25, 0.25, 0.25));
        m.compute_geometry(&points, &faces).expect("geometry");
        m.build_cell_face_maps();
        m
    }

    fn decay_controls(dt: Scalar) -> TurbulenceControls {
        let mut ctrl = TurbulenceControls {
            steady: false,
            delta_t: dt,
            k_relax: 1.0,
            eps_relax: 1.0,
            nut_max_coeff: 1e8,
            ..Default::default()
        };
        ctrl.k_solver.tolerance = 1e-14;
        ctrl.k_solver.rel_tol = 0.0;
        ctrl.k_solver.report_residuals = false;
        ctrl.epsilon_solver = ctrl.k_solver;
        ctrl
    }

    // ----------------------------------------------------------------------
    //  The coefficients
    // ----------------------------------------------------------------------

    /// The identity the whole blend rests on, and it is checkable with no
    /// mesh, no device and no flow.
    ///
    /// Substituting `epsilon = beta* k omega` into Launder & Spalding's
    /// epsilon equation gives `gamma_2 = C_1 - 1` and
    /// `beta_2 = beta*(C_2 - 1)`. If SPEC-LIT §6.3's tabulated `0.44` and
    /// `0.0828` did NOT satisfy those, "set 2 is the transformed k-epsilon"
    /// would be a claim about a model this code does not contain.
    #[test]
    fn set_two_is_the_transformed_k_epsilon() {
        let c = KOmegaSstCoeffs::default();
        let ke = KEpsilonCoeffs::default();

        assert!(
            ((c.gamma_2 - (ke.c1 - 1.0)).abs() as f64)
                < crate::precision::roundoff_tol(1e-12),
            "gamma_2 = {} but C_1 - 1 = {}",
            c.gamma_2,
            ke.c1 - 1.0
        );
        assert!(
            (c.beta_2 - c.beta_star * (ke.c2 - 1.0)).abs() < 1e-12,
            "beta_2 = {} but beta*(C_2 - 1) = {}",
            c.beta_2,
            c.beta_star * (ke.c2 - 1.0)
        );

        let (c1, c2) = c.k_epsilon_equivalent();
        assert!((c1 - 1.44).abs() < 1e-12, "{c1}");
        assert!((c2 - 1.92).abs() < 1e-12, "{c2}");

        // And the consequence: the two models decay at the same rate.
        assert!(((c.decay_exponent(0.0) - 1.0 / (ke.c2 - 1.0)).abs() as f64)
            < crate::precision::roundoff_tol(1e-12));
        // At F1 = 1 it is Wilcox's, with SST's own beta_1 = 0.075.
        assert!(((c.decay_exponent(1.0) - 0.09 / 0.075).abs() as f64)
            < crate::precision::roundoff_tol(1e-12));
    }

    /// Set 1 is the inner k-omega set, and it is NOT Wilcox's 1988 set - the
    /// two share `gamma` and differ in `beta` and `sigma_k`. Pinned because
    /// mixing them is the easiest possible mistake to make in this file, and
    /// it would be invisible: the model would still converge.
    #[test]
    fn the_two_coefficient_sets_are_the_tabulated_ones() {
        let c = KOmegaSstCoeffs::default();
        assert!((c.sigma_k1 - 0.85).abs() < 1e-15);
        assert!((c.sigma_w1 - 0.5).abs() < 1e-15);
        assert!((c.beta_1 - 0.075).abs() < 1e-15);
        assert!((c.gamma_1 - 5.0 / 9.0).abs() < 1e-15);

        assert!((c.sigma_k2 - 1.0).abs() < 1e-15);
        assert!((c.sigma_w2 - 0.856).abs() < 1e-15);
        assert!((c.beta_2 - 0.0828).abs() < 1e-15);
        assert!((c.gamma_2 - 0.44).abs() < 1e-15);

        assert!((c.beta_star - 0.09).abs() < 1e-15);
        assert!((c.a1 - 0.31).abs() < 1e-15);
        assert!((c.b1 - 1.0).abs() < 1e-15);
        assert!((c.c1 - 10.0).abs() < 1e-15);

        let w = KOmegaCoeffs::default();
        assert!(
            (c.beta_1 - w.beta).abs() > 1e-4,
            "SST's beta_1 has been overwritten with Wilcox's beta"
        );
    }

    // ----------------------------------------------------------------------
    //  The blending functions
    // ----------------------------------------------------------------------

    /// SPEC-LIT §22: "`F1 = 1` at a wall, `-> 0` in the free stream, monotone".
    ///
    /// Driven directly, with no mesh and no model: uniform `k` and `omega`, no
    /// gradients, and `y` swept over six decades. Both surviving branches of
    /// `arg1` - the turbulent length scale `sqrt(k)/(beta* omega y)` and the
    /// viscous `500 nu/(y² omega)` - fall monotonically with `y`, and the
    /// cross-diffusion branch is inactive because `grad k . grad omega` is
    /// zero and `CD_kw+` is at its floor. So `F1` must fall monotonically from
    /// one to zero, and there is nothing else it could be doing.
    #[test]
    // f32 (F32-16): 1-1e-12 rounds up to 1.0 in f32, strict > fails
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn f1_is_one_at_a_wall_and_zero_in_the_free_stream() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let c = KOmegaSstCoeffs::default();
        let kern = SstKernels::new(&gpu)?;

        let n = 64usize;
        let nu: Scalar = 1e-5;
        let k0: Scalar = 1e-2;
        let w0: Scalar = 10.0;

        // 1e-6 m to 10 m, geometric. Seven decades, because `arg1` falls like
        // `1/y` and `F1 = tanh(arg1^4)` therefore falls like `y^-4`: at one
        // metre it is still 1.5e-4, which is small but is not zero.
        let ys: Vec<Scalar> = (0..n)
            .map(|i| 1e-6 * 10.0_f64.powf(7.0 * i as f64 / (n - 1) as f64) as Scalar)
            .collect();

        let y = gpu.upload(&ys)?;
        let k = gpu.upload(&vec![k0; n])?;
        let w = gpu.upload(&vec![w0; n])?;
        let gk = gpu.upload(&vec![Vec3::ZERO; n])?;
        let gw = gpu.upload(&vec![Vec3::ZERO; n])?;

        let mut f1: DevBuf<Scalar> = gpu.zeros(n)?;
        let mut f2: DevBuf<Scalar> = gpu.zeros(n)?;

        sst_blending(
            &gpu, &kern, &mut f1, &mut f2, &k, &w, &gk, &gw, &y, nu, c.beta_star,
            c.sigma_w2, n,
        )?;
        gpu.sync()?;

        let f1 = gpu.download(&f1)?;
        let f2 = gpu.download(&f2)?;

        assert!(
            f1[0] > 1.0 - 1e-12,
            "F1 at y = {} is {}, not one at the wall",
            ys[0],
            f1[0]
        );
        assert!(
            *f1.last().unwrap_or(&1.0) < 1e-6,
            "F1 at y = {} is {}, not zero in the free stream",
            ys[n - 1],
            f1[n - 1]
        );

        for i in 1..n {
            assert!(
                f1[i] <= f1[i - 1] + 1e-15,
                "F1 rose between y = {} and y = {}: {} -> {}",
                ys[i - 1],
                ys[i],
                f1[i - 1],
                f1[i]
            );
            assert!((0.0..=1.0).contains(&f1[i]), "F1 = {} is out of range", f1[i]);
            assert!(f2[i] <= f2[i - 1] + 1e-15, "F2 rose");
            assert!((0.0..=1.0).contains(&f2[i]), "F2 = {} is out of range", f2[i]);
        }

        // F2's argument is the larger of the two - `2 sqrt(k)/(beta* omega y)`
        // against `sqrt(k)/(beta* omega y)` - and tanh is increasing, so F2
        // can never be below F1 where the turbulent branch is the active one.
        // It is also raised to the second power rather than the fourth, which
        // is what makes it the wider of the two functions.
        assert!(
            f2[n - 1] >= f1[n - 1],
            "F2 {} fell below F1 {} in the free stream",
            f2[n - 1],
            f1[n - 1]
        );

        Ok(())
    }

    /// The third branch of `arg1` is the one that carries the cross-diffusion
    /// information, and with it switched on `F1` must fall - that branch is a
    /// `min`, so it can only ever lower the argument.
    #[test]
    fn cross_diffusion_can_only_lower_f1() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let c = KOmegaSstCoeffs::default();
        let kern = SstKernels::new(&gpu)?;

        let n = 32usize;
        let nu: Scalar = 1e-5;
        let ys: Vec<Scalar> = (0..n)
            .map(|i| 1e-4 * 10.0_f64.powf(4.0 * i as f64 / (n - 1) as f64) as Scalar)
            .collect();

        let y = gpu.upload(&ys)?;
        let k = gpu.upload(&vec![1e-2 as Scalar; n])?;
        let w = gpu.upload(&vec![10.0 as Scalar; n])?;

        let zero = gpu.upload(&vec![Vec3::ZERO; n])?;
        let gk = gpu.upload(&vec![Vec3::new(1.0, 0.0, 0.0); n])?;
        let gw = gpu.upload(&vec![Vec3::new(1e3, 0.0, 0.0); n])?;

        let mut a: DevBuf<Scalar> = gpu.zeros(n)?;
        let mut b: DevBuf<Scalar> = gpu.zeros(n)?;
        let mut f2: DevBuf<Scalar> = gpu.zeros(n)?;

        sst_blending(
            &gpu, &kern, &mut a, &mut f2, &k, &w, &zero, &zero, &y, nu, c.beta_star,
            c.sigma_w2, n,
        )?;
        sst_blending(
            &gpu, &kern, &mut b, &mut f2, &k, &w, &gk, &gw, &y, nu, c.beta_star,
            c.sigma_w2, n,
        )?;
        gpu.sync()?;

        let a = gpu.download(&a)?;
        let b = gpu.download(&b)?;

        let mut lowered_somewhere = false;
        for i in 0..n {
            assert!(
                b[i] <= a[i] + 1e-14,
                "cell {i}: cross-diffusion RAISED F1, {} -> {}",
                a[i],
                b[i]
            );
            if b[i] < a[i] - 1e-6 {
                lowered_somewhere = true;
            }
        }
        assert!(
            lowered_somewhere,
            "the cross-diffusion branch never engaged, so this test measured nothing"
        );

        Ok(())
    }

    // ----------------------------------------------------------------------
    //  The blend, against the two models it blends
    // ----------------------------------------------------------------------

    /// Decaying homogeneous isotropic turbulence, which is the state in which
    /// SST reduces EXACTLY to one of its two limbs: `U = 0` makes `S`, `G` and
    /// both gradients vanish, so the eddy-viscosity limiter is inactive, the
    /// production limiter is inactive, the cross-diffusion term is zero and
    /// the diffusivities multiply a zero laplacian. What is left is
    /// `dk/dt = -beta* k omega`, `domega/dt = -blend(beta) omega²`.
    ///
    /// Returns `k` at `t_end`.
    fn sst_decay(
        gpu: &Gpu,
        hm: &HostMesh,
        mesh: &GpuMesh,
        f1: Scalar,
        k0: Scalar,
        w0: Scalar,
        dt: Scalar,
        steps: usize,
    ) -> Result<(Scalar, Scalar)> {
        let u = GpuVectorField::zeros(gpu, mesh, "U")?;
        let phi = GpuSurfaceScalarField::zeros(gpu, mesh, "phi")?;
        let flow = FlowState::new(&u, &phi, 1e-3);
        let no_walls = crate::field_setup::WallFaces::none(hm.n_boundary_faces);
        let no_roughness = crate::field_setup::NutRoughness::none(hm.n_boundary_faces);

        // No wall in this test: a uniform distance is enough, because F1 is
        // forced and nothing else reads y.
        let y = gpu.upload(&vec![crate::walldistance::NO_WALL; mesh.n_cells])?;

        let mut model = KOmegaSst::new(
            gpu,
            hm,
            mesh,
            KOmegaSstCoeffs::default(),
            decay_controls(dt),
            WallFunctionCoeffs::default(),
            &no_walls,
            &y,
            &no_roughness,
        )?;
        model.force_f1(Some(f1));

        gpu.write(&mut model.k_mut().f, &vec![k0; mesh.n_cells])?;
        gpu.write(&mut model.omega_mut().f, &vec![w0; mesh.n_cells])?;
        model.initialise(gpu, &flow)?;

        for _ in 0..steps {
            model.correct(gpu, &flow)?;
        }
        gpu.sync()?;

        let k = gpu.download(&model.k().f)?;
        let w = gpu.download(&model.omega().f)?;
        Ok((k[0], w[0]))
    }

    /// SPEC-LIT §22: "`F1 -> 1` everywhere forced -> reproduces k-omega".
    ///
    /// Against an actual `KOmega` run, not against an analytic curve, and with
    /// `KOmega` given SST's set-1 coefficients - which is the whole content of
    /// the claim. Wilcox's own `beta = 0.072` would NOT reproduce it, and the
    /// second half of the test checks that too, so a pass cannot be an
    /// accident of a loose tolerance.
    #[test]
    fn forcing_f1_to_one_reproduces_k_omega() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let hm = quiet_box();
        let mesh = GpuMesh::upload(&gpu, &hm)?;

        let (k0, w0): (Scalar, Scalar) = (1.0, 2.0);
        let dt: Scalar = 0.02;
        let steps = 1000;

        let (k_sst, w_sst) = sst_decay(&gpu, &hm, &mesh, 1.0, k0, w0, dt, steps)?;

        // k-omega with SST's set 1.
        let sst = KOmegaSstCoeffs::default();
        let coeffs = KOmegaCoeffs {
            beta_star: sst.beta_star,
            beta: sst.beta_1,
            gamma: sst.gamma_1,
            alpha_k: sst.sigma_k1,
            alpha_omega: sst.sigma_w1,
        };

        let u = GpuVectorField::zeros(&gpu, &mesh, "U")?;
        let phi = GpuSurfaceScalarField::zeros(&gpu, &mesh, "phi")?;
        let flow = FlowState::new(&u, &phi, 1e-3);
        let no_walls = crate::field_setup::WallFaces::none(hm.n_boundary_faces);
        let no_roughness = crate::field_setup::NutRoughness::none(hm.n_boundary_faces);

        let mut kw = KOmega::new(
            &gpu,
            &hm,
            &mesh,
            coeffs,
            decay_controls(dt),
            WallFunctionCoeffs::default(),
            &no_walls,
            &no_roughness,
        )?;
        gpu.write(&mut kw.k_mut().f, &vec![k0; mesh.n_cells])?;
        gpu.write(&mut kw.omega_mut().f, &vec![w0; mesh.n_cells])?;
        kw.initialise(&gpu, &flow)?;
        for _ in 0..steps {
            kw.correct(&gpu, &flow)?;
        }
        gpu.sync()?;

        let k_ref = gpu.download(&kw.k().f)?[0];
        let w_ref = gpu.download(&kw.omega().f)?[0];

        assert!(
            ((k_sst - k_ref).abs() as f64)
                <= crate::precision::roundoff_tol(1e-11) * k_ref as f64,
            "SST with F1 = 1 gave k = {k_sst}, k-omega with set 1 gave {k_ref}"
        );
        assert!(
            ((w_sst - w_ref).abs() as f64)
                <= crate::precision::roundoff_tol(1e-11) * w_ref as f64,
            "SST with F1 = 1 gave omega = {w_sst}, k-omega with set 1 gave {w_ref}"
        );

        // And the control: Wilcox's own beta is a different model, and this
        // test would not be measuring anything if it could not tell them apart.
        let k_wilcox = k0
            * (1.0 + KOmegaCoeffs::default().beta * w0 * dt * steps as Scalar)
                .powf(-KOmegaCoeffs::default().decay_exponent());
        assert!(
            (k_sst - k_wilcox).abs() > 1e-3 * k_sst,
            "set 1 and Wilcox's 1988 set are indistinguishable here, so the \
             tolerance above is measuring nothing"
        );

        Ok(())
    }

    /// SPEC-LIT §17 and §30.2: SST's buoyancy production must collapse onto
    /// k-omega's when `F1 = 1`, because `gamma_b` is then exactly `gamma_1`
    /// and the two models are otherwise identical at that limit (see
    /// `forcing_f1_to_one_reproduces_k_omega`). A separate implementation of
    /// the same term that happened to agree at `F1 = 1` by accident would be
    /// a much less useful thing to have proven.
    #[test]
    fn forcing_f1_to_one_reproduces_k_omega_with_buoyancy() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let hm = quiet_box();
        let mesh = GpuMesh::upload(&gpu, &hm)?;
        let n = mesh.n_cells;

        // T varies with j (the y direction) only: cell c -> j = c/4 on this
        // 4x4x1 mesh (SPEC-LIT's i-fastest cell ordering, `box_mesh`'s own
        // `cell(i,j,k) = i + nx*(j + ny*k)`).
        let t_vals: Vec<Scalar> = (0..n).map(|c| 300.0 + 10.0 * ((c / 4) as Scalar)).collect();
        let build_t = |gpu: &Gpu, mesh: &GpuMesh| -> Result<GpuScalarField> {
            let mut t = GpuScalarField::zeros(gpu, mesh, "T")?;
            gpu.write(&mut t.f, &t_vals)?;
            let fld = FieldKernels::new(gpu)?;
            correct_boundary_conditions(gpu, &fld, &mut t, mesh)?;
            Ok(t)
        };

        let buoy = BuoyancyProduction {
            g: Vec3::new(0.0, -9.81, 0.0),
            prt: 0.85,
            c3: crate::turbulence::C3Mode::Constant(0.0),
            epsilon_stable_branch: true,
            t_min: 1.0,
            form: crate::momentum::BuoyancyForm::DensityRatio,
        };

        let (k0, w0): (Scalar, Scalar) = (1.0, 2.0);
        let dt: Scalar = 0.02;
        let steps = 200;

        let (k_sst, w_sst) = {
            let u = GpuVectorField::zeros(&gpu, &mesh, "U")?;
            let phi = GpuSurfaceScalarField::zeros(&gpu, &mesh, "phi")?;
            let flow = FlowState::new(&u, &phi, 1e-3);
            let no_walls = crate::field_setup::WallFaces::none(hm.n_boundary_faces);
            let no_roughness = crate::field_setup::NutRoughness::none(hm.n_boundary_faces);
            let y = gpu.upload(&vec![crate::walldistance::NO_WALL; n])?;

            let mut model = KOmegaSst::new(
                &gpu,
                &hm,
                &mesh,
                KOmegaSstCoeffs::default(),
                decay_controls(dt),
                WallFunctionCoeffs::default(),
                &no_walls,
                &y,
                &no_roughness,
            )?;
            model.force_f1(Some(1.0));
            model.set_buoyancy(buoy)?;

            gpu.write(&mut model.k_mut().f, &vec![k0; n])?;
            gpu.write(&mut model.omega_mut().f, &vec![w0; n])?;
            model.initialise(&gpu, &flow)?;

            let t = build_t(&gpu, &mesh)?;
            for _ in 0..steps {
                model.correct_buoyant(&gpu, &flow, Some(&t))?;
            }
            gpu.sync()?;
            (
                gpu.download(&model.k().f)?[0],
                gpu.download(&model.omega().f)?[0],
            )
        };

        let (k_ref, w_ref) = {
            let sst = KOmegaSstCoeffs::default();
            let coeffs = KOmegaCoeffs {
                beta_star: sst.beta_star,
                beta: sst.beta_1,
                gamma: sst.gamma_1,
                alpha_k: sst.sigma_k1,
                alpha_omega: sst.sigma_w1,
            };
            let u = GpuVectorField::zeros(&gpu, &mesh, "U")?;
            let phi = GpuSurfaceScalarField::zeros(&gpu, &mesh, "phi")?;
            let flow = FlowState::new(&u, &phi, 1e-3);
            let no_walls = crate::field_setup::WallFaces::none(hm.n_boundary_faces);
            let no_roughness = crate::field_setup::NutRoughness::none(hm.n_boundary_faces);

            let mut kw = KOmega::new(
                &gpu,
                &hm,
                &mesh,
                coeffs,
                decay_controls(dt),
                WallFunctionCoeffs::default(),
                &no_walls,
                &no_roughness,
            )?;
            kw.set_buoyancy(buoy)?;
            gpu.write(&mut kw.k_mut().f, &vec![k0; n])?;
            gpu.write(&mut kw.omega_mut().f, &vec![w0; n])?;
            kw.initialise(&gpu, &flow)?;

            let t = build_t(&gpu, &mesh)?;
            for _ in 0..steps {
                kw.correct_buoyant(&gpu, &flow, Some(&t))?;
            }
            gpu.sync()?;
            (gpu.download(&kw.k().f)?[0], gpu.download(&kw.omega().f)?[0])
        };

        assert!(
            (k_sst - k_ref).abs() <= 1e-10 * k_ref.abs().max(1.0),
            "SST F1=1 with buoyancy gave k = {k_sst}, k-omega gave {k_ref}"
        );
        assert!(
            (w_sst - w_ref).abs() <= 1e-10 * w_ref.abs().max(1.0),
            "SST F1=1 with buoyancy gave omega = {w_sst}, k-omega gave {w_ref}"
        );

        // The control: buoyancy must have actually changed something, or the
        // agreement above would be measuring nothing.
        let (k_sst_no_b, _) = sst_decay(&gpu, &hm, &mesh, 1.0, k0, w0, dt, steps)?;
        assert!(
            (k_sst - k_sst_no_b).abs() > 1e-6 * k_sst_no_b.abs().max(1.0),
            "buoyancy made no difference to k; the term is not being applied"
        );

        Ok(())
    }

    /// SPEC-LIT §22: "`F1 -> 0` everywhere forced -> reproduces the
    /// transformed k-epsilon".
    ///
    /// Against an actual `KEpsilon` run. The two are started from the same
    /// physical state - `epsilon_0 = beta* k_0 omega_0` is the definition that
    /// makes the transform a transform - and are then integrated
    /// independently. They solve different equations in different variables,
    /// so they agree to time-discretisation error rather than to round-off,
    /// and the tolerance says so.
    #[test]
    fn forcing_f1_to_zero_reproduces_the_transformed_k_epsilon() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let hm = quiet_box();
        let mesh = GpuMesh::upload(&gpu, &hm)?;

        let sst = KOmegaSstCoeffs::default();
        let (k0, w0): (Scalar, Scalar) = (1.0, 2.0);
        let e0 = sst.beta_star * k0 * w0;

        let dt: Scalar = 0.01;
        let steps = 2000;
        let t_end = dt * steps as Scalar;

        let (k_sst, w_sst) = sst_decay(&gpu, &hm, &mesh, 0.0, k0, w0, dt, steps)?;

        let u = GpuVectorField::zeros(&gpu, &mesh, "U")?;
        let phi = GpuSurfaceScalarField::zeros(&gpu, &mesh, "phi")?;
        let flow = FlowState::new(&u, &phi, 1e-3);
        let no_walls = crate::field_setup::WallFaces::none(hm.n_boundary_faces);
        let no_roughness = crate::field_setup::NutRoughness::none(hm.n_boundary_faces);

        let mut ke = KEpsilon::new(
            &gpu,
            &hm,
            &mesh,
            KEpsilonCoeffs::default(),
            decay_controls(dt),
            WallFunctionCoeffs::default(),
            &no_walls,
            &no_roughness,
        )?;
        gpu.write(&mut ke.k_mut().f, &vec![k0; mesh.n_cells])?;
        gpu.write(&mut ke.epsilon_mut().f, &vec![e0; mesh.n_cells])?;
        ke.initialise(&gpu, &flow)?;
        for _ in 0..steps {
            ke.correct(&gpu, &flow)?;
        }
        gpu.sync()?;

        let k_ref = gpu.download(&ke.k().f)?[0];
        let e_ref = gpu.download(&ke.epsilon().f)?[0];

        // 0.5 %. The two integrate DIFFERENT equations in different variables
        // - `omega` against `epsilon` - with the same step, so their
        // time-discretisation errors are different sizes and only the
        // continuous limits coincide. At this step each is within 0.2 % of the
        // analytic curve asserted at the bottom of this test, and they are
        // within 0.12 % of each other; halving `dt` halves both.
        assert!(
            (k_sst - k_ref).abs() < 5e-3 * k_ref,
            "SST with F1 = 0 gave k = {k_sst}, k-epsilon gave {k_ref}"
        );

        // And in the epsilon variable, through the transform that defines it.
        let e_sst = sst.beta_star * k_sst * w_sst;
        assert!(
            (e_sst - e_ref).abs() < 1e-2 * e_ref,
            "beta* k omega = {e_sst} from SST, epsilon = {e_ref} from k-epsilon"
        );

        // The analytic decay law both are supposed to be following, so that a
        // shared bug in the two integrators cannot make them agree.
        let n_exp = sst.decay_exponent(0.0);
        let k_exact = k0 * (1.0 + sst.beta_2 * w0 * t_end).powf(-n_exp);
        assert!(
            (k_sst - k_exact).abs() < 0.02 * k_exact,
            "k({t_end}) = {k_sst}, the transformed k-epsilon decay law gives {k_exact}"
        );

        Ok(())
    }

    // ----------------------------------------------------------------------
    //  The eddy viscosity
    // ----------------------------------------------------------------------

    /// `nu_t = a_1 k/max(a_1 omega, b_1 F_2 S)` - both branches, and the point
    /// at which it switches.
    ///
    /// With `S = 0` it must be exactly `k/omega`, which is what makes SST a
    /// k-omega model at all; with `S` large it must be `a_1 k/(b_1 F_2 S)`,
    /// which is Bradshaw's `tau = a_1 k`.
    #[test]
    fn nut_is_shear_limited_only_where_the_shear_is_large() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let c = KOmegaSstCoeffs::default();
        let kern = SstKernels::new(&gpu)?;

        let (k0, w0): (Scalar, Scalar) = (0.44, 7.5);
        let f2v: Scalar = 1.0;

        let n = 3usize;
        let ss: Vec<Scalar> = vec![0.0, 0.5 * c.a1 * w0 / (c.b1 * f2v), 100.0 * w0];

        let k = gpu.upload(&vec![k0; n])?;
        let w = gpu.upload(&vec![w0; n])?;
        let f2 = gpu.upload(&vec![f2v; n])?;
        let s = gpu.upload(&ss)?;
        let mut nut: DevBuf<Scalar> = gpu.zeros(n)?;

        sst_nut(&gpu, &kern, &mut nut, &k, &w, &f2, &s, c.a1, c.b1, 1e30, n)?;
        gpu.sync()?;
        let nut = gpu.download(&nut)?;

        let unlimited = k0 / w0;
        assert!(
            (nut[0] - unlimited).abs() <= 1e-14 * unlimited,
            "at S = 0, nu_t = {} and k/omega = {unlimited}",
            nut[0]
        );
        assert!(
            (nut[1] - unlimited).abs() <= 1e-14 * unlimited,
            "below the switch the limiter must be inert, got {}",
            nut[1]
        );

        let limited = c.a1 * k0 / (c.b1 * f2v * ss[2]);
        assert!(
            (nut[2] - limited).abs() <= 1e-14 * limited,
            "above the switch, nu_t = {} and a1 k/(b1 F2 S) = {limited}",
            nut[2]
        );
        assert!(nut[2] < unlimited, "the limiter did not limit anything");

        Ok(())
    }

    /// A wall distance of the wrong length is a mistake that would otherwise
    /// read off the end of the buffer in every blending pass.
    #[test]
    fn a_mismatched_wall_distance_is_an_error() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let hm = quiet_box();
        let mesh = GpuMesh::upload(&gpu, &hm)?;
        let no_walls = crate::field_setup::WallFaces::none(hm.n_boundary_faces);
        let no_roughness = crate::field_setup::NutRoughness::none(hm.n_boundary_faces);
        let short: DevBuf<Scalar> = gpu.zeros(hm.n_cells - 1)?;

        assert!(KOmegaSst::new(
            &gpu,
            &hm,
            &mesh,
            KOmegaSstCoeffs::default(),
            decay_controls(1e-3),
            WallFunctionCoeffs::default(),
            &no_walls,
            &short,
            &no_roughness,
        )
        .is_err());

        Ok(())
    }

    // SPEC-LIT §156.6 (DST-05): the rho-weighted form's six rows, written
    // once in tests/shared/ and run here and by tests/sst_rho.rs (both
    // builds).
    use crate as ofgpu;
    include!("../../tests/shared/sst_rho_cases.rs");
}
