// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! Wilcox's 2006 k-omega on the device - SPEC-LIT §143.3.
//!
//! Written from:
//!   Wilcox, "Formulation of the k-omega Turbulence Model Revisited",
//!     *AIAA J.* 46(11) (2008) 2823-2838, doi:10.2514/1.36541, and Wilcox,
//!     *Turbulence Modeling for CFD*, 3rd ed., DCW Industries (2006), as
//!     SPEC-LIT §143.2 transcribes the NASA TMR page (cited, not read)
//!   Patankar, *Numerical Heat Transfer and Fluid Flow* (1980), §4.2
//!   ofgpu `SPEC-LIT.md` §143.3, which states the device form, and §6.1 for
//!     the *DESIGN* bounding shared with the 1988 model
//! No GPL-licensed source was consulted.
//!
//! ```text
//! nu_t      = k/omega_hat,  omega_hat = max(omega, C_lim sqrt(max(P, 0)/beta*))
//! P         = 2 S:S - (2/3)(div U)^2     (sstProductionByNut's arithmetic)
//!
//! Dk/Dt     = div((nu + sigma_k k/omega) grad k)     + G - beta* k omega
//! Domega/Dt = div((nu + sigma_w k/omega) grad omega) + gamma (omega/omega_hat) max(P, 0)
//!             - beta_0 f_beta omega^2 + (sigma_do/omega) max(grad k . grad omega, 0)
//!
//! f_beta    = (1 + 85 chi)/(1 + 100 chi),  chi = |O_ij O_jk Sh_ki| / (beta* omega)^3
//! ```
//!
//! The k equation is 1988's (`k_omega.rs`) with the `k/omega` diffusivity:
//! `G = nu_t P` from [`RasCore::update_flow_derived`] with the wall-cell
//! override, the sink `beta* omega` and `(2/3) div U` as a `Susp`. The omega
//! production `gamma (omega/omega_hat) P` is `gamma (omega/k) nu_t P` with
//! `nu_t = k/omega_hat`, written without the division by `k` (the oracle's
//! pipe form, SPEC-LIT §143.2). `r = k/omega` (omega, not omega_hat) is
//! formed once per `correct`, after the wall functions, and both equations'
//! face diffusivities read it through [`face_diffusivity`].
//!
//! Not built (SPEC-LIT §143.3, "Not claimed"): the low-Re variant, the
//! compressibility correction, a production limiter (the 2006 model has
//! none) and any buoyancy production.
//!
//! The kernels are `cuda/k_omega_2006.cu`. [`twin`] is the host f64 mirror
//! the tests hold the kernels against, and that `vv::rans1d`'s own functions
//! hold the twin against.

use cudarc::driver::{CudaFunction, PushKernelArg};

use crate::device::{cfg_for, DevBuf, Gpu, KernelSet};
use crate::error::{Error, Result};
use crate::field::GpuScalarField;
use crate::field_ops::{advance_time_levels, correct_boundary_conditions};
use crate::fv::{fvc_grad_scalar_scheme, fvm_sp, fvm_su, fvm_susp};
use crate::mesh::{GpuMesh, HostMesh};
use crate::solver::SolverPerformance;
use crate::turbulence::{
    bound_k, bound_omega, face_diffusivity, k_omega_k_sources, nut_boundary, FlowState,
    RasCore, TurbKernels, TurbulenceControls,
};
use crate::wallfunctions::WallFunctionCoeffs;
use crate::{Label, Scalar, Tensor, Vec3};

/// The constants of Wilcox (2006), SPEC-LIT (143.15). The dictionary names
/// a case will use (T20-TRB-03b) are given per field.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KOmega2006Coeffs {
    /// `beta*` (`betaStar`), the k sink coefficient.
    pub beta_star: Scalar,
    /// `beta_0` (`beta0`); the omega sink is `beta_0 f_beta omega^2`.
    pub beta_0: Scalar,
    /// `gamma` (`gamma`), 13/25.
    pub gamma: Scalar,
    /// `sigma_k` (`alphaK`) in `nu + sigma_k k/omega`.
    pub sigma_k: Scalar,
    /// `sigma_w` (`alphaOmega`) in `nu + sigma_w k/omega`.
    pub sigma_w: Scalar,
    /// `sigma_do` (`sigmaDo`), the cross-diffusion coefficient where
    /// `grad k . grad omega > 0`.
    pub sigma_do: Scalar,
    /// `C_lim` (`Clim`), the stress limiter's coefficient.
    pub c_lim: Scalar,
    /// The numerator coefficient of `f_beta` (85). Not read from a case: it
    /// defines `f_beta` itself. A field so a test can set it.
    pub f_beta_num: Scalar,
    /// The denominator coefficient of `f_beta` (100). As `f_beta_num`.
    pub f_beta_den: Scalar,
}

impl Default for KOmega2006Coeffs {
    /// `vv::rans1d::Wilcox2006Coeffs::default()`, the TMR page's constants.
    fn default() -> Self {
        Self {
            beta_star: 0.09,
            beta_0: 0.0708,
            gamma: 13.0 / 25.0,
            sigma_k: 0.6,
            sigma_w: 0.5,
            sigma_do: 1.0 / 8.0,
            c_lim: 7.0 / 8.0,
            f_beta_num: 85.0,
            f_beta_den: 100.0,
        }
    }
}

impl KOmega2006Coeffs {
    /// beta*/beta_0: decaying isotropic turbulence's k ~ t^-n (f_beta = 1 there).
    ///
    /// With `U = 0`, `chi = 0` so `f_beta = 1` and the model is 1988's decay
    /// with `beta = beta_0`: `omega = omega_0/(1 + beta_0 omega_0 t)` and
    /// `k = k_0 (1 + beta_0 omega_0 t)^(-beta*/beta_0)`.
    pub fn decay_exponent(&self) -> Scalar {
        self.beta_star / self.beta_0
    }
}

// ==========================================================================
//  Kernels
// ==========================================================================

/// Every entry point in `cuda/k_omega_2006.cu`, resolved once.
pub struct Kw06Kernels {
    ratio: CudaFunction,
    nut: CudaFunction,
    omega_sources: CudaFunction,
}

impl Kw06Kernels {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        let k = KernelSet::new(gpu, crate::kernels::K_OMEGA_2006)?;
        Ok(Self {
            ratio: k.func("kw06Ratio")?,
            nut: k.func("kw06Nut")?,
            omega_sources: k.func("kw06OmegaSources")?,
        })
    }
}

/// At least `want` elements (a part's per-cell buffers carry halo room the
/// kernels never read, SPEC-LIT 139.6).
fn expect_len<T>(buf: &DevBuf<T>, want: usize, what: &str) -> Result<()> {
    if buf.len() < want {
        Err(Error::Config(format!(
            "kOmega2006: `{what}` has {} elements, expected {want}",
            buf.len()
        )))
    } else {
        Ok(())
    }
}

/// `r = k/omega` for the diffusivities, SPEC-LIT (143.22): 0 where
/// `max(k, 0) = 0`, `nut_max` where `omega <= 0`, else `min(k/omega, nut_max)`.
/// Over the first `n` values - cells, or boundary faces.
pub fn kw06_ratio(
    gpu: &Gpu,
    k: &Kw06Kernels,
    r: &mut DevBuf<Scalar>,
    kk: &DevBuf<Scalar>,
    w: &DevBuf<Scalar>,
    nut_max: Scalar,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    expect_len(r, n, "r")?;
    expect_len(kk, n, "k")?;
    expect_len(w, n, "omega")?;
    let nl = n as Label;
    let f = k.ratio.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(r)
            .arg(kk)
            .arg(w)
            .arg(&nut_max)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// `nu_t = min(max(k, 0)/omega_hat, nut_max)`, SPEC-LIT (143.19).
#[allow(clippy::too_many_arguments)]
pub fn kw06_nut(
    gpu: &Gpu,
    k: &Kw06Kernels,
    nut: &mut DevBuf<Scalar>,
    kk: &DevBuf<Scalar>,
    w: &DevBuf<Scalar>,
    grad_u: &DevBuf<Tensor>,
    c: &KOmega2006Coeffs,
    nut_max: Scalar,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    expect_len(nut, n, "nut")?;
    expect_len(kk, n, "k")?;
    expect_len(w, n, "omega")?;
    expect_len(grad_u, n, "grad_u")?;
    let nl = n as Label;
    let f = k.nut.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(nut)
            .arg(kk)
            .arg(w)
            .arg(grad_u)
            .arg(&c.beta_star)
            .arg(&c.c_lim)
            .arg(&nut_max)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// The omega equation's `su` and `sp`, SPEC-LIT (143.20)-(143.21).
#[allow(clippy::too_many_arguments)]
pub fn kw06_omega_sources(
    gpu: &Gpu,
    k: &Kw06Kernels,
    su: &mut DevBuf<Scalar>,
    sp: &mut DevBuf<Scalar>,
    w: &DevBuf<Scalar>,
    grad_u: &DevBuf<Tensor>,
    grad_k: &DevBuf<Vec3>,
    grad_w: &DevBuf<Vec3>,
    c: &KOmega2006Coeffs,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    expect_len(su, n, "su")?;
    expect_len(sp, n, "sp")?;
    expect_len(w, n, "omega")?;
    expect_len(grad_u, n, "grad_u")?;
    expect_len(grad_k, n, "grad_k")?;
    expect_len(grad_w, n, "grad_w")?;
    let nl = n as Label;
    let f = k.omega_sources.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(su)
            .arg(sp)
            .arg(w)
            .arg(grad_u)
            .arg(grad_k)
            .arg(grad_w)
            .arg(&c.gamma)
            .arg(&c.beta_0)
            .arg(&c.beta_star)
            .arg(&c.sigma_do)
            .arg(&c.c_lim)
            .arg(&c.f_beta_num)
            .arg(&c.f_beta_den)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

// ==========================================================================
//  The model
// ==========================================================================

/// Wilcox (2006) k-omega, resident on the device.
pub struct KOmega2006<'m> {
    core: RasCore<'m>,
    coeffs: KOmega2006Coeffs,
    k: GpuScalarField,
    omega: GpuScalarField,
    /// `r = k/omega` on the cells and boundary faces, rebuilt once per
    /// `correct`; never written to disk.
    ratio: GpuScalarField,
    grad_k: DevBuf<Vec3>,
    grad_w: DevBuf<Vec3>,
    /// A second handle set, so [`face_diffusivity`] can run inside the fill
    /// closure while `core` is borrowed (Spalart-Allmaras's pattern).
    turb: TurbKernels,
    kern: Kw06Kernels,
}

impl<'m> KOmega2006<'m> {
    /// `wall_faces` and `roughness` as for [`crate::models::KOmega::new`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gpu: &Gpu,
        hm: &HostMesh,
        mesh: &'m GpuMesh,
        coeffs: KOmega2006Coeffs,
        ctrl: TurbulenceControls,
        wall: WallFunctionCoeffs,
        wall_faces: &crate::field_setup::WallFaces,
        roughness: &crate::field_setup::NutRoughness,
    ) -> Result<Self> {
        let nc = mesh.n_local().max(1);
        Ok(Self {
            core: RasCore::new(gpu, hm, mesh, ctrl, wall, wall_faces, roughness)?,
            coeffs,
            k: GpuScalarField::zeros(gpu, mesh, "k")?,
            omega: GpuScalarField::zeros(gpu, mesh, "omega")?,
            ratio: GpuScalarField::zeros(gpu, mesh, "kOmega2006:r")?,
            grad_k: gpu.zeros(nc)?,
            grad_w: gpu.zeros(nc)?,
            turb: TurbKernels::new(gpu)?,
            kern: Kw06Kernels::new(gpu)?,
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
    /// See [`crate::turbulence::RasCore::freeze_nut`].
    pub fn freeze_nut(&mut self, gpu: &Gpu) -> Result<()> {
        self.core.freeze_nut(gpu)
    }
    pub fn coeffs(&self) -> &KOmega2006Coeffs {
        &self.coeffs
    }

    /// `k`, `omega` and `nut`, named, in that order - as
    /// [`crate::models::KOmega::named_fields`].
    pub fn named_fields(&self) -> Vec<(&'static str, &GpuScalarField)> {
        vec![("k", &self.k), ("omega", &self.omega), ("nut", &self.core.nut)]
    }

    /// [`Self::named_fields`], mutable - for `0/` upload and `.mcr` restore.
    pub fn named_fields_mut(&mut self) -> Vec<(&'static str, &mut GpuScalarField)> {
        vec![
            ("k", &mut self.k),
            ("omega", &mut self.omega),
            ("nut", &mut self.core.nut),
        ]
    }
    pub fn core(&self) -> &RasCore<'m> {
        &self.core
    }
    pub fn core_mut(&mut self) -> &mut RasCore<'m> {
        &mut self.core
    }

    // ---- set-up -----------------------------------------------------------

    /// Bound the initial fields, evaluate their boundaries, build `grad U`
    /// and the first `nu_t`. Call once, after the initial fields are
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

        correct_boundary_conditions(gpu, &self.core.fld, &mut self.k, self.core.mesh)?;
        correct_boundary_conditions(gpu, &self.core.fld, &mut self.omega, self.core.mesh)?;

        // kw06_nut reads grad U (the stress limiter), so it must exist first.
        self.core.update_flow_derived(gpu, flow)?;

        self.correct_nut(gpu, flow)?;
        self.core.store_k_prev(gpu, &self.k.f)?;

        // SPEC-LIT 105.17: the next `correct` is a first step again.
        self.core.restart_time_steps();
        Ok(())
    }

    // ---- one outer iteration ---------------------------------------------

    /// Solve `omega`, then `k`, then update `nu_t`. Returns `(omega, k)`
    /// performance, as [`crate::models::KOmega::correct`] does.
    pub fn correct(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
    ) -> Result<(SolverPerformance, SolverPerformance)> {
        let n = self.core.mesh.n_cells;
        let nbf = self.core.mesh.n_boundary_faces;
        let ctrl = self.core.ctrl;
        let wall = self.core.wall;
        let c = self.coeffs;
        let nu = flow.nu;
        let nut_max = self.core.nut_max(nu);

        self.core.store_k_prev(gpu, &self.k.f)?;
        advance_time_levels(gpu, &self.core.fld, &mut self.k)?;
        advance_time_levels(gpu, &self.core.fld, &mut self.omega)?;
        self.core.open_time_step(ctrl.delta_t);

        self.core.update_flow_derived(gpu, flow)?;

        // Wall functions, as 1988: nu_t on the wall faces, then omega and G
        // in the wall-adjacent cells.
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

        // grad k, grad omega (the cross-diffusion) and r = k/omega (both
        // diffusivities), all from the start-of-sweep k and omega.
        fvc_grad_scalar_scheme(
            gpu,
            &self.core.fv,
            &mut self.grad_k,
            &self.k,
            self.core.mesh,
            ctrl.grad_scheme,
        )?;
        fvc_grad_scalar_scheme(
            gpu,
            &self.core.fv,
            &mut self.grad_w,
            &self.omega,
            self.core.mesh,
            ctrl.grad_scheme,
        )?;
        kw06_ratio(gpu, &self.kern, &mut self.ratio.f, &self.k.f, &self.omega.f, nut_max, n)?;
        if nbf > 0 {
            kw06_ratio(
                gpu,
                &self.kern,
                &mut self.ratio.bf,
                &self.k.bf,
                &self.omega.bf,
                nut_max,
                nbf,
            )?;
        }

        // ---- omega -------------------------------------------------------
        {
            let Self { core, turb, ratio, omega, .. } = self;
            let psi: &GpuScalarField = omega;
            let r: &GpuScalarField = ratio;
            core.assemble_transport_with_face_diffusivity(
                gpu,
                flow,
                psi,
                ctrl.eps_conv(),
                |gamma, b_gamma, mesh| {
                    face_diffusivity(gpu, turb, gamma, b_gamma, r, mesh, nu, c.sigma_w)
                },
            )?;
        }

        kw06_omega_sources(
            gpu,
            &self.kern,
            &mut self.core.su,
            &mut self.core.sp,
            &self.omega.f,
            &self.core.grad_u,
            &self.grad_k,
            &self.grad_w,
            &c,
            n,
        )?;
        fvm_su(gpu, &self.core.fv, &mut self.core.a, self.core.mesh, &self.core.su, 1.0)?;
        fvm_sp(gpu, &self.core.fv, &mut self.core.a, self.core.mesh, &self.core.sp, 1.0)?;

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
        correct_boundary_conditions(gpu, &self.core.fld, &mut self.omega, self.core.mesh)?;

        // ---- k -----------------------------------------------------------
        // The SAME r as the omega equation's (the oracle forms both
        // diffusivities from the start-of-sweep k and omega).
        {
            let Self { core, turb, ratio, k, .. } = self;
            let psi: &GpuScalarField = k;
            let r: &GpuScalarField = ratio;
            core.assemble_transport_with_face_diffusivity(
                gpu,
                flow,
                psi,
                ctrl.k_conv(),
                |gamma, b_gamma, mesh| {
                    face_diffusivity(gpu, turb, gamma, b_gamma, r, mesh, nu, c.sigma_k)
                },
            )?;
        }

        k_omega_k_sources(
            gpu,
            &self.core.turb,
            &mut self.core.sp,
            &mut self.core.susp,
            &self.omega.f,
            &self.core.div_u,
            c.beta_star,
            n,
        )?;

        fvm_su(gpu, &self.core.fv, &mut self.core.a, self.core.mesh, &self.core.g, 1.0)?;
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
        correct_boundary_conditions(gpu, &self.core.fld, &mut self.k, self.core.mesh)?;

        self.correct_nut(gpu, flow)?;

        Ok((w_perf, k_perf))
    }

    /// `nu_t = k/omega_hat` from the `grad U` of the last
    /// [`RasCore::update_flow_derived`], its boundary values, and the
    /// wall-function override.
    pub fn correct_nut(&mut self, gpu: &Gpu, flow: &FlowState) -> Result<()> {
        let n = self.core.mesh.n_cells;
        let ctrl = self.core.ctrl;
        let wall = self.core.wall;
        let nut_max = self.core.nut_max(flow.nu);

        kw06_nut(
            gpu,
            &self.kern,
            &mut self.core.nut.f,
            &self.k.f,
            &self.omega.f,
            &self.core.grad_u,
            &self.coeffs,
            nut_max,
            n,
        )?;

        correct_boundary_conditions(gpu, &self.core.fld, &mut self.core.nut, self.core.mesh)?;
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
        self.core.convergence_measure(gpu, &self.k.f)
    }
}

// ==========================================================================
//  The host twin
// ==========================================================================

/// The host f64 mirror of `cuda/k_omega_2006.cu`, in both builds (SPEC-LIT
/// §118.2: oracles are f64). `g[i][j] = dU_j/dx_i`, the DEVICE layout, and
/// every function follows the kernel's expression order. A test reference,
/// not a code path: nothing outside the tests calls it.
pub mod twin {
    use super::KOmega2006Coeffs;

    /// [`KOmega2006Coeffs`] in f64.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct Coeffs64 {
        pub beta_star: f64,
        pub beta_0: f64,
        pub gamma: f64,
        pub sigma_k: f64,
        pub sigma_w: f64,
        pub sigma_do: f64,
        pub c_lim: f64,
        pub f_beta_num: f64,
        pub f_beta_den: f64,
    }

    impl From<&KOmega2006Coeffs> for Coeffs64 {
        fn from(c: &KOmega2006Coeffs) -> Self {
            Self {
                beta_star: f64::from(c.beta_star),
                beta_0: f64::from(c.beta_0),
                gamma: f64::from(c.gamma),
                sigma_k: f64::from(c.sigma_k),
                sigma_w: f64::from(c.sigma_w),
                sigma_do: f64::from(c.sigma_do),
                c_lim: f64::from(c.c_lim),
                f_beta_num: f64::from(c.f_beta_num),
                f_beta_den: f64::from(c.f_beta_den),
            }
        }
    }

    /// `P = dd - (2/3) tr²`, `sstProductionByNut`'s order.
    pub fn production(g: &[[f64; 3]; 3]) -> f64 {
        let tr = g[0][0] + g[1][1] + g[2][2];
        let dd = (g[0][0] + g[0][0]) * g[0][0]
            + (g[0][1] + g[1][0]) * g[0][1]
            + (g[0][2] + g[2][0]) * g[0][2]
            + (g[1][0] + g[0][1]) * g[1][0]
            + (g[1][1] + g[1][1]) * g[1][1]
            + (g[1][2] + g[2][1]) * g[1][2]
            + (g[2][0] + g[0][2]) * g[2][0]
            + (g[2][1] + g[1][2]) * g[2][1]
            + (g[2][2] + g[2][2]) * g[2][2];
        dd - (2.0 / 3.0) * tr * tr
    }

    /// `D = Σ|(g_ij + g_ji) g_ij| + (2/3) tr²`: the magnitude scale of
    /// [`production`]'s terms, the condition companion a tolerance uses.
    pub fn production_abs(g: &[[f64; 3]; 3]) -> f64 {
        let tr = g[0][0] + g[1][1] + g[2][2];
        let mut d = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                d += ((g[i][j] + g[j][i]) * g[i][j]).abs();
            }
        }
        d + (2.0 / 3.0) * tr * tr
    }

    /// `omega_hat = max(omega, C_lim sqrt(max(P, 0)/beta*))`.
    pub fn omega_hat(c: &Coeffs64, w: f64, g: &[[f64; 3]; 3]) -> f64 {
        let pc = production(g).max(0.0);
        w.max(c.c_lim * (pc / c.beta_star).sqrt())
    }

    /// `O_ij` and `Sh_ij = S_ij - (tr/2) delta_ij`, as the kernel forms them.
    fn o_sh(g: &[[f64; 3]; 3]) -> ([[f64; 3]; 3], [[f64; 3]; 3]) {
        let tr = g[0][0] + g[1][1] + g[2][2];
        let mut o = [[0.0f64; 3]; 3];
        let mut sh = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                o[i][j] = (g[i][j] - g[j][i]) / 2.0;
                sh[i][j] = (g[i][j] + g[j][i]) / 2.0;
            }
            sh[i][i] -= tr / 2.0;
        }
        (o, sh)
    }

    /// `(sum, Σ|term|)` over `O_ij O_jk Sh_ki`, i then j then k.
    fn chi_sums(g: &[[f64; 3]; 3]) -> (f64, f64) {
        let (o, sh) = o_sh(g);
        let (mut sum, mut abs) = (0.0f64, 0.0f64);
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    let t = o[i][j] * o[j][k] * sh[k][i];
                    sum += t;
                    abs += t.abs();
                }
            }
        }
        (sum, abs)
    }

    /// `chi = |Σ O_ij O_jk Sh_ki| / (beta* omega)³`.
    pub fn chi(c: &Coeffs64, w: f64, g: &[[f64; 3]; 3]) -> f64 {
        let bw = c.beta_star * w;
        chi_sums(g).0.abs() / (bw * bw * bw)
    }

    /// `T = Σ|O_ij O_jk Sh_ki| / (beta* omega)³`, the condition companion of
    /// [`chi`].
    pub fn chi_terms_abs(c: &Coeffs64, w: f64, g: &[[f64; 3]; 3]) -> f64 {
        let bw = c.beta_star * w;
        chi_sums(g).1 / (bw * bw * bw)
    }

    /// `f_beta = (1 + num chi)/(1 + den chi)`.
    pub fn f_beta(c: &Coeffs64, w: f64, g: &[[f64; 3]; 3]) -> f64 {
        let x = chi(c, w, g);
        (1.0 + c.f_beta_num * x) / (1.0 + c.f_beta_den * x)
    }

    /// `(sigma_do/omega) dot` where `dot = grad k . grad omega > 0`, else
    /// exactly `+0.0`.
    pub fn cross_diffusion(c: &Coeffs64, w: f64, gk: [f64; 3], gw: [f64; 3]) -> f64 {
        let dot = gk[0] * gw[0] + gk[1] * gw[1] + gk[2] * gw[2];
        if dot > 0.0 {
            c.sigma_do / w * dot
        } else {
            0.0
        }
    }

    /// `(su, sp)` of the omega equation.
    pub fn omega_sources(
        c: &Coeffs64,
        w: f64,
        g: &[[f64; 3]; 3],
        gk: [f64; 3],
        gw: [f64; 3],
    ) -> (f64, f64) {
        let pc = production(g).max(0.0);
        let wh = omega_hat(c, w, g);
        let su = c.gamma * (w / wh) * pc + cross_diffusion(c, w, gk, gw);
        let sp = c.beta_0 * f_beta(c, w, g) * w;
        (su, sp)
    }

    /// `nu_t = min(max(k, 0)/omega_hat, nut_max)`, `nut_max` where
    /// `omega_hat <= 0`.
    pub fn nut(c: &Coeffs64, k: f64, w: f64, g: &[[f64; 3]; 3], nut_max: f64) -> f64 {
        let wh = omega_hat(c, w, g);
        let kc = k.max(0.0);
        let v = if wh > 0.0 { kc / wh } else { nut_max };
        v.min(nut_max)
    }

    /// `r`: 0 where `max(k, 0) = 0`, else `min(k/omega, nut_max)`, and
    /// `nut_max` where `omega <= 0`.
    pub fn ratio(k: f64, w: f64, nut_max: f64) -> f64 {
        let kc = k.max(0.0);
        if kc == 0.0 {
            0.0
        } else if w > 0.0 {
            (kc / w).min(nut_max)
        } else {
            nut_max
        }
    }
}

// ==========================================================================
//  Tests
// ==========================================================================

#[cfg(test)]
mod tests {
    use super::twin::{self, Coeffs64};
    use super::*;
    use crate::field::{GpuSurfaceScalarField, GpuVectorField};
    use crate::precision::roundoff_tol;
    use crate::vv::rans1d::{self, Controls, Model, PipeCase, PipeMesh, Wilcox2006Coeffs};

    fn gpu() -> Option<Gpu> {
        Gpu::new(0).ok()
    }

    /// The oracle's constants as the twin's f64 set - the same in both builds.
    fn oracle64() -> Coeffs64 {
        let o = Wilcox2006Coeffs::default();
        Coeffs64 {
            beta_star: o.beta_star,
            beta_0: o.beta_0,
            gamma: o.gamma,
            sigma_k: o.sigma_k,
            sigma_w: o.sigma_w,
            sigma_do: o.sigma_d,
            c_lim: o.c_lim,
            f_beta_num: o.f_beta_num,
            f_beta_den: o.f_beta_den,
        }
    }

    fn transpose(g: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let mut t = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                t[i][j] = g[j][i];
            }
        }
        t
    }

    fn rel(a: f64, b: f64) -> f64 {
        if b == 0.0 {
            a.abs()
        } else {
            (a - b).abs() / b.abs()
        }
    }

    /// A fixed LCG over [0, 1): a set that is the same on every run.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// 200 tensors with entries in [-50, 50] and omega in [0.1, 1e3]
    /// (log-uniform), device layout.
    fn tensor_set() -> Vec<([[f64; 3]; 3], f64)> {
        let mut r = Lcg(0x2006_0143);
        (0..200)
            .map(|_| {
                let mut g = [[0.0f64; 3]; 3];
                for row in g.iter_mut() {
                    for v in row.iter_mut() {
                        *v = -50.0 + 100.0 * r.next();
                    }
                }
                (g, 10f64.powf(-1.0 + 4.0 * r.next()))
            })
            .collect()
    }

    /// T-A1: D2's defaults are the oracle's, and gamma = 13/25 is the TMR
    /// page's log-layer identity at kappa = 0.40 (SPEC-LIT 143.2).
    #[test]
    fn the_coefficients_are_the_oracles_and_gamma_closes_the_log_layer() {
        let c = KOmega2006Coeffs::default();
        let o = Wilcox2006Coeffs::default();
        let pairs = [
            ("beta_star", c.beta_star, o.beta_star),
            ("beta_0", c.beta_0, o.beta_0),
            ("gamma", c.gamma, o.gamma),
            ("sigma_k", c.sigma_k, o.sigma_k),
            ("sigma_w", c.sigma_w, o.sigma_w),
            ("sigma_do", c.sigma_do, o.sigma_d),
            ("c_lim", c.c_lim, o.c_lim),
            ("f_beta_num", c.f_beta_num, o.f_beta_num),
            ("f_beta_den", c.f_beta_den, o.f_beta_den),
        ];
        for (name, mine, theirs) in pairs {
            // f64: `==` the oracle's; single: `==` the oracle's rounded to f32.
            assert!(mine == theirs as Scalar, "{name}: {mine} against the oracle's {theirs}");
        }
        if cfg!(not(feature = "single")) {
            assert_eq!(Coeffs64::from(&c), oracle64());
        }

        // The identity on the f64 set, the same in both builds.
        let t = oracle64();
        let rhs = t.beta_0 / t.beta_star - t.sigma_w * 0.40 * 0.40 / t.beta_star.sqrt();
        assert!((t.gamma - rhs).abs() <= 1e-15, "gamma {} against {rhs}", t.gamma);

        assert!(c.decay_exponent() == c.beta_star / c.beta_0);
    }

    /// T-A2 (a): on the oracle's own converged level-0 pipe, cell by cell.
    #[test]
    fn the_twin_is_the_oracle_on_pipe_states_and_on_tensors() -> Result<()> {
        let oc = Wilcox2006Coeffs::default();
        let c = oracle64();
        let mesh = PipeMesh::tg0(0)?;
        let case = PipeCase::tg0(576.69);
        let sol = rans1d::solve_wilcox_2006(
            &mesh,
            &case,
            &oc,
            &Controls::for_model(Model::Wilcox2006),
        )?;
        let n = mesh.n();
        let gu = rans1d::gauss_grad(&mesh, &sol.u, 0.0);
        let gk = rans1d::gauss_grad(&mesh, &sol.k, 0.0);
        let gw = rans1d::gauss_grad(&mesh, &sol.omega, sol.omega[n - 1]);
        let mut worst = [0.0f64; 4];
        let (mut neg, mut pos) = (0usize, 0usize);
        for j in 0..n {
            let om = sol.omega[j];
            // Device layout: U_z varies with x, so (i, j) = (0, 2).
            let mut g = [[0.0f64; 3]; 3];
            g[0][2] = gu[j];
            let gkv = [gk[j], 0.0, 0.0];
            let gwv = [gw[j], 0.0, 0.0];

            let ohat = rans1d::wilcox2006_omega_hat(&oc, om, gu[j]);
            let nut_o = sol.k[j].max(0.0) / ohat;
            let su_o = oc.gamma * (om / ohat) * gu[j] * gu[j]
                + rans1d::wilcox2006_cross_diffusion(&oc, &gkv, &gwv, om);
            let g_oracle = [[0.0; 3], [0.0; 3], [gu[j], 0.0, 0.0]];
            let sp_o = oc.beta_0 * rans1d::wilcox2006_f_beta(&oc, &g_oracle, om) * om;

            let (su, sp) = twin::omega_sources(&c, om, &g, gkv, gwv);
            let got = [
                rel(twin::omega_hat(&c, om, &g), ohat),
                rel(twin::nut(&c, sol.k[j], om, &g, f64::INFINITY), nut_o),
                rel(su, su_o),
                rel(sp, sp_o),
            ];
            for (w, v) in worst.iter_mut().zip(got) {
                *w = w.max(v);
            }
            assert!(
                got.iter().all(|&v| v <= 1e-14),
                "cell {j}: omega {om}, dU/drho {}, k {}: rel (omega_hat, nut, su, sp) {got:?}",
                gu[j],
                sol.k[j]
            );
            // (c) on the pipe: +0.0 bits wherever gk gw <= 0.
            let cross = twin::cross_diffusion(&c, om, gkv, gwv);
            if gk[j] * gw[j] <= 0.0 {
                assert_eq!(cross.to_bits(), 0, "cell {j}: gk gw {}", gk[j] * gw[j]);
                neg += 1;
            } else {
                assert!(cross > 0.0, "cell {j}");
                pos += 1;
            }
        }
        println!(
            "T-A2 (a) level-0 pipe, {n} cells: worst rel omega_hat {:.3e}, nut {:.3e}, \
             su {:.3e}, sp {:.3e}; cross-diffusion zero in {neg}, positive in {pos}",
            worst[0], worst[1], worst[2], worst[3]
        );
        assert!(neg > 0 && pos > 0, "both cross-diffusion sets must be non-empty");

        // (b) tests/rans1d.rs's non-shear tensor, transposed into the device
        // layout, and 200 LCG tensors against the oracle on the transpose.
        let g_o = [[1.0, 2.0, 0.0], [1.0, 0.0, 3.0], [0.0, 1.0, 0.0]];
        let fb = twin::f_beta(&c, 10.0, &transpose(&g_o));
        assert!(rel(fb, 85729.0 / 100729.0) <= 1e-15, "f_beta {fb}");
        assert!(rel(fb, rans1d::wilcox2006_f_beta(&oc, &g_o, 10.0)) <= 1e-15, "f_beta {fb}");

        let mut worst_b = 0.0f64;
        for (i, (g, w)) in tensor_set().iter().enumerate() {
            let t = twin::chi_terms_abs(&c, *w, g);
            let d = (twin::f_beta(&c, *w, g)
                - rans1d::wilcox2006_f_beta(&oc, &transpose(g), *w))
            .abs();
            let bound = 1e-14 * (1.0 + 16.0 * t);
            worst_b = worst_b.max(d / bound);
            assert!(d <= bound, "tensor {i}: omega {w}, |df_beta| {d:.3e} > {bound:.3e}, g {g:?}");
        }
        println!("T-A2 (b) 200 tensors: worst |df_beta|/(1e-14 (1 + 16 T)) {worst_b:.3e}");

        // (c) the zero clause: a negative, an orthogonal and a cancelling dot.
        for (gk, gw) in [
            ([1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]),
            ([1.0, 0.0, 0.0], [0.0, 5.0, 0.0]),
            ([1.0, 1.0, 0.0], [1.0, -1.0, 0.0]),
        ] {
            assert_eq!(twin::cross_diffusion(&c, 3.0, gk, gw).to_bits(), 0, "{gk:?} . {gw:?}");
        }
        Ok(())
    }

    /// T-A3: the omega sources split as Patankar asks (su >= 0, sp >= 0),
    /// and nu_t and r stay in [0, nut_max], over the T-A2 (b) set, signed k,
    /// a rounding-negative P and a negative grad k . grad omega.
    #[test]
    fn the_sources_are_patankar_signed() {
        let c = oracle64();
        let nut_max = 1e3;
        let mut set = tensor_set();
        // Isotropic compression: P is zero in exact arithmetic, and the
        // rounding leaves some of these slightly negative.
        let mut n_negative = 0;
        for a in [0.3, 2.9, 12.3, 0.7, 47.1, 3.3] {
            let g = [[-a, 0.0, 0.0], [0.0, -a, 0.0], [0.0, 0.0, -a]];
            if twin::production(&g) < 0.0 {
                n_negative += 1;
            }
            set.push((g, 7.0));
        }
        assert!(n_negative > 0, "no isotropic tensor here gives a negative P");
        let grads = [
            ([1.0, 2.0, 3.0], [0.5, -0.1, 0.2]),
            ([1.0, 2.0, 3.0], [-0.5, -0.1, -0.2]),
        ];
        for (g, w) in &set {
            for k in [-1e-6, 0.0, 1e-3] {
                for (gk, gw) in grads {
                    let (su, sp) = twin::omega_sources(&c, *w, g, gk, gw);
                    let nut = twin::nut(&c, k, *w, g, nut_max);
                    let r = twin::ratio(k, *w, nut_max);
                    let all = [su, sp, nut, r];
                    assert!(all.iter().all(|v| v.is_finite()), "{all:?} at {g:?}, {w}, {k}");
                    assert!(su >= 0.0 && sp >= 0.0, "su {su}, sp {sp} at {g:?}, omega {w}");
                    assert!((0.0..=nut_max).contains(&nut), "nut {nut}");
                    assert!((0.0..=nut_max).contains(&r), "r {r}");
                }
            }
        }
        println!("T-A3: {} tensors, {n_negative} with P < 0 by rounding", set.len());
    }

    fn quiet_box() -> HostMesh {
        let (mut m, points, faces) =
            crate::mesh::topology::tests::box_mesh([4, 4, 4], Vec3::new(0.25, 0.25, 0.25));
        m.compute_geometry(&points, &faces).expect("geometry");
        m.build_cell_face_maps();
        m
    }

    /// A unit block, `n` cells per axis with `y` graded `ey`:1, every
    /// patch a plain `patch`.
    fn block(n: [usize; 3], ey: Scalar) -> Result<HostMesh> {
        use crate::blockgen::{build_mesh, BlockSpec, GradedAxis};
        let ax = |n: usize, e: Scalar| GradedAxis { lo: 0.0, hi: 1.0, n, expansion: e, two_sided: false };
        build_mesh(&BlockSpec {
            x: ax(n[0], 1.0),
            y: ax(n[1], ey),
            z: ax(n[2], 1.0),
            patch_type: ["patch", "patch", "patch", "patch", "patch", "patch"].map(String::from),
            ..Default::default()
        })
    }

    /// A unit block graded 20:1 in y.
    fn graded_box() -> Result<HostMesh> {
        block([5, 12, 4], 20.0)
    }

    fn u_of(p: Vec3) -> Vec3 {
        let (x, y, z) = (p.x, p.y, p.z);
        Vec3::new(
            (2.0 * x + y).sin() * z + y * y,
            (x - 3.0 * z).cos() + x * y,
            x * (0.3 * y).exp() - z * z,
        )
    }
    fn k_of(p: Vec3) -> Scalar {
        0.01 * (1.5 + (5.0 * p.x + 3.0 * p.y + p.z).sin())
    }
    fn w_of(p: Vec3) -> Scalar {
        let s = 13.0 * p.x + 7.0 * p.y + 5.0 * p.z;
        (10.0 as Scalar).powf(1.0 + 2.0 * (s - s.floor()))
    }

    fn g64(t: &Tensor) -> [[f64; 3]; 3] {
        let f = f64::from;
        [
            [f(t.xx), f(t.xy), f(t.xz)],
            [f(t.yx), f(t.yy), f(t.yz)],
            [f(t.zx), f(t.zy), f(t.zz)],
        ]
    }
    fn v64(v: &Vec3) -> [f64; 3] {
        [f64::from(v.x), f64::from(v.y), f64::from(v.z)]
    }

    /// The device inputs of T-A4 on one mesh, downloaded.
    struct Inputs {
        grad_u: DevBuf<Tensor>,
        grad_k: DevBuf<Vec3>,
        grad_w: DevBuf<Vec3>,
        k: DevBuf<Scalar>,
        w: DevBuf<Scalar>,
        h_grad_u: Vec<Tensor>,
        h_grad_k: Vec<Vec3>,
        h_grad_w: Vec<Vec3>,
        h_k: Vec<Scalar>,
        h_w: Vec<Scalar>,
    }

    fn inputs(gpu: &Gpu, hm: &HostMesh, mesh: &GpuMesh) -> Result<Inputs> {
        let fv = crate::fv::FvKernels::new(gpu)?;
        let n = hm.n_cells;

        let mut u = GpuVectorField::zeros(gpu, mesh, "U")?;
        let uc: Vec<Vec3> = hm.c[..n].iter().map(|&p| u_of(p)).collect();
        let ub: Vec<Vec3> = hm.b_cf.iter().map(|&p| u_of(p)).collect();
        gpu.write(&mut u.f, &uc)?;
        gpu.write(&mut u.bf, &ub)?;

        let mut k = GpuScalarField::zeros(gpu, mesh, "k")?;
        let kc: Vec<Scalar> = hm.c[..n]
            .iter()
            .enumerate()
            .map(|(i, &p)| if i % 7 == 0 { -1e-6 } else { k_of(p) })
            .collect();
        gpu.write(&mut k.f, &kc)?;
        gpu.write(&mut k.bf, &hm.b_cf.iter().map(|&p| k_of(p)).collect::<Vec<_>>())?;

        let mut w = GpuScalarField::zeros(gpu, mesh, "omega")?;
        gpu.write(&mut w.f, &hm.c[..n].iter().map(|&p| w_of(p)).collect::<Vec<_>>())?;
        gpu.write(&mut w.bf, &hm.b_cf.iter().map(|&p| w_of(p)).collect::<Vec<_>>())?;

        let mut grad_u: DevBuf<Tensor> = gpu.zeros(mesh.n_local())?;
        let mut grad_k: DevBuf<Vec3> = gpu.zeros(mesh.n_local())?;
        let mut grad_w: DevBuf<Vec3> = gpu.zeros(mesh.n_local())?;
        crate::fv::fvc_grad_vector(gpu, &fv, &mut grad_u, &u, mesh)?;
        let gauss = crate::fv::GradScheme::GAUSS;
        fvc_grad_scalar_scheme(gpu, &fv, &mut grad_k, &k, mesh, gauss)?;
        fvc_grad_scalar_scheme(gpu, &fv, &mut grad_w, &w, mesh, gauss)?;
        gpu.sync()?;

        Ok(Inputs {
            h_grad_u: gpu.download(&grad_u)?[..n].to_vec(),
            h_grad_k: gpu.download(&grad_k)?[..n].to_vec(),
            h_grad_w: gpu.download(&grad_w)?[..n].to_vec(),
            h_k: gpu.download(&k.f)?[..n].to_vec(),
            h_w: gpu.download(&w.f)?[..n].to_vec(),
            grad_u,
            grad_k,
            grad_w,
            k: k.f,
            w: w.f,
        })
    }

    /// The three launchers' outputs on one input set: (r, nut, su, sp).
    type Outputs = (Vec<Scalar>, Vec<Scalar>, Vec<Scalar>, Vec<Scalar>);

    fn launch_all(
        gpu: &Gpu,
        kern: &Kw06Kernels,
        x: &Inputs,
        c: &KOmega2006Coeffs,
        nut_max: Scalar,
        n: usize,
    ) -> Result<Outputs> {
        let mut r: DevBuf<Scalar> = gpu.zeros(n)?;
        let mut nut: DevBuf<Scalar> = gpu.zeros(n)?;
        let mut su: DevBuf<Scalar> = gpu.zeros(n)?;
        let mut sp: DevBuf<Scalar> = gpu.zeros(n)?;
        kw06_ratio(gpu, kern, &mut r, &x.k, &x.w, nut_max, n)?;
        kw06_nut(gpu, kern, &mut nut, &x.k, &x.w, &x.grad_u, c, nut_max, n)?;
        kw06_omega_sources(
            gpu, kern, &mut su, &mut sp, &x.w, &x.grad_u, &x.grad_k, &x.grad_w, c, n,
        )?;
        gpu.sync()?;
        Ok((gpu.download(&r)?, gpu.download(&nut)?, gpu.download(&su)?, gpu.download(&sp)?))
    }

    /// T-A4: the three kernels against the host twin, per cell, on three
    /// meshes and two `nut_max`, plus the boundary-face ratio rows, and the
    /// launches replayed bit for bit.
    #[test]
    fn the_device_kernels_match_the_host_twin() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };
        let kern = Kw06Kernels::new(&gpu)?;
        let c = KOmega2006Coeffs::default();
        let c64 = Coeffs64::from(&c);
        let tol = roundoff_tol(1e-13);
        let meshes = [
            ("4^3 box", quiet_box()),
            ("jittered 8^3", crate::solid::prototype::jittered_block(8, 0.25)?),
            ("graded 20:1 in y", graded_box()?),
        ];
        let mut misses = 0usize;
        for (name, hm) in &meshes {
            let mesh = GpuMesh::upload(&gpu, hm)?;
            let n = hm.n_cells;
            let x = inputs(&gpu, hm, &mesh)?;

            // The clipping cap: the 70th percentile of the twin's positive nu_t.
            let mut pos: Vec<f64> = (0..n)
                .map(|i| {
                    let g = g64(&x.h_grad_u[i]);
                    twin::nut(&c64, x.h_k[i].into(), x.h_w[i].into(), &g, f64::INFINITY)
                })
                .filter(|&v| v > 0.0)
                .collect();
            pos.sort_by(|a, b| a.total_cmp(b));
            let clip = pos[pos.len() * 7 / 10] as Scalar;

            for (label, nut_max) in [("inactive", 1e20 as Scalar), ("clipping", clip)] {
                let out = launch_all(&gpu, &kern, &x, &c, nut_max, n)?;
                let again = launch_all(&gpu, &kern, &x, &c, nut_max, n)?;
                let bits = |v: &[Scalar]| v.iter().map(|s| s.to_bits()).collect::<Vec<_>>();
                assert!(
                    bits(&out.0) == bits(&again.0)
                        && bits(&out.1) == bits(&again.1)
                        && bits(&out.2) == bits(&again.2)
                        && bits(&out.3) == bits(&again.3),
                    "{name}, {label}: a second launch differs"
                );
                let (worst, m, limited, fb) =
                    compare_cells(name, label, &x, &out, &c64, nut_max, tol, n);
                misses += m;
                let clipped = out.1.iter().filter(|&&v| v == nut_max).count();
                println!(
                    "T-A4 {name} ({n} cells), nut_max {label} {nut_max:.4e}: worst \
                     |d|/(tol(|v|+A)) r {:.3e}, nut {:.3e}, su {:.3e}, sp {:.3e}; \
                     {clipped} cells clipped, limiter active in {limited}, f_beta < 1 in {fb}; \
                     tol {tol:.1e}",
                    worst[0], worst[1], worst[2], worst[3]
                );
                if label == "clipping" {
                    assert!(10 * clipped >= n, "{name}: {clipped} of {n} cells clipped");
                }
            }
            misses += boundary_ratio_rows(&gpu, &kern, hm, tol)?;
        }
        assert_eq!(misses, 0, "T-A4: {misses} value(s) outside the twin's tolerance (printed above)");
        Ok(())
    }

    /// Per cell `|v_dev - v_twin| <= tol (|v_twin| + A)`, A as the T-A4
    /// table. Returns the worst `|d|/(tol(|v|+A))` per value and the misses,
    /// each printed with its cell's inputs.
    #[allow(clippy::too_many_arguments)]
    fn compare_cells(
        name: &str,
        label: &str,
        x: &Inputs,
        out: &Outputs,
        c: &Coeffs64,
        nut_max: Scalar,
        tol: f64,
        n: usize,
    ) -> ([f64; 4], usize, usize, usize) {
        let nm = f64::from(nut_max);
        let mut worst = [0.0f64; 4];
        let mut misses = 0usize;
        let (mut limited, mut f_beta_below_1) = (0usize, 0usize);
        for i in 0..n {
            let g = g64(&x.h_grad_u[i]);
            let (k, w) = (f64::from(x.h_k[i]), f64::from(x.h_w[i]));
            let (gk, gw) = (v64(&x.h_grad_k[i]), v64(&x.h_grad_w[i]));

            let pc = twin::production(&g).max(0.0);
            let d = twin::production_abs(&g);
            let wh = twin::omega_hat(c, w, &g);
            let nut = twin::nut(c, k, w, &g, nm);
            let (su, sp) = twin::omega_sources(c, w, &g, gk, gw);
            let gkgw: f64 = (0..3).map(|j| (gk[j] * gw[j]).abs()).sum();
            limited += usize::from(wh > w);
            f_beta_below_1 += usize::from(twin::f_beta(c, w, &g) < 1.0);

            let rows = [
                ("r", out.0[i], twin::ratio(k, w, nm), 0.0),
                ("nut", out.1[i], nut, if wh > w && pc > 0.0 { nut * d / pc } else { 0.0 }),
                ("su", out.2[i], su, c.gamma * (w / wh) * d + c.sigma_do / w * gkgw),
                ("sp", out.3[i], sp, c.beta_0 * w * 16.0 * twin::chi_terms_abs(c, w, &g)),
            ];
            for (j, (what, dev, tw, a)) in rows.into_iter().enumerate() {
                let bound = tol * (tw.abs() + a);
                let delta = (f64::from(dev) - tw).abs();
                let ratio = if bound > 0.0 {
                    delta / bound
                } else if delta == 0.0 {
                    0.0
                } else {
                    f64::INFINITY
                };
                worst[j] = worst[j].max(ratio);
                if ratio > 1.0 {
                    misses += 1;
                    println!(
                        "T-A4 MISS {name}, {label}, cell {i}, {what}: device {dev:e}, twin {tw:e}, \
                         A {a:e}; inputs k {k:e}, omega {w:e}, grad U {g:?}, grad k {gk:?}, \
                         grad omega {gw:?}"
                    );
                }
            }
        }
        (worst, misses, limited, f_beta_below_1)
    }

    /// `kw06_ratio` over the boundary faces, with the (0, 0) -> 0,
    /// (1e-3, 0) -> nut_max and (-1e-6, 5) -> 0 rows, run twice.
    fn boundary_ratio_rows(gpu: &Gpu, kern: &Kw06Kernels, hm: &HostMesh, tol: f64) -> Result<usize> {
        let nbf = hm.n_boundary_faces;
        let nut_max: Scalar = 0.5;
        let mut kb: Vec<Scalar> = hm.b_cf.iter().map(|&p| k_of(p)).collect();
        let mut wb: Vec<Scalar> = hm.b_cf.iter().map(|&p| w_of(p)).collect();
        (kb[0], wb[0]) = (0.0, 0.0);
        (kb[1], wb[1]) = (1e-3, 0.0);
        (kb[2], wb[2]) = (-1e-6, 5.0);
        let (dk, dw) = (gpu.upload(&kb)?, gpu.upload(&wb)?);
        let mut r: DevBuf<Scalar> = gpu.zeros(nbf)?;
        kw06_ratio(gpu, kern, &mut r, &dk, &dw, nut_max, nbf)?;
        gpu.sync()?;
        let first = gpu.download(&r)?;
        kw06_ratio(gpu, kern, &mut r, &dk, &dw, nut_max, nbf)?;
        gpu.sync()?;
        let second = gpu.download(&r)?;
        assert!(first.iter().zip(&second).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(first[0].to_bits(), (0.0 as Scalar).to_bits(), "(k, omega) = (0, 0)");
        assert_eq!(first[1].to_bits(), nut_max.to_bits(), "(k, omega) = (1e-3, 0)");
        assert_eq!(first[2].to_bits(), (0.0 as Scalar).to_bits(), "(k, omega) = (-1e-6, 5)");
        let mut misses = 0;
        for f in 3..nbf {
            let tw = twin::ratio(kb[f].into(), wb[f].into(), nut_max.into());
            if (f64::from(first[f]) - tw).abs() > tol * tw.abs() {
                misses += 1;
                println!("T-A4 MISS boundary face {f}: r {:e}, twin {tw:e}, k {:e}, omega {:e}", first[f], kb[f], wb[f]);
            }
        }
        Ok(misses)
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
        // Under single, the house single input setting (1e-6 in at most 100
        // sweeps, tests/vof_ras.rs `tight()`), not a gate tolerance.
        ctrl.k_solver.tolerance = if cfg!(feature = "single") { 1e-6 } else { 1e-14 };
        if cfg!(feature = "single") {
            ctrl.k_solver.max_iter = 100;
        }
        ctrl.k_solver.rel_tol = 0.0;
        ctrl.k_solver.report_residuals = false;
        ctrl.epsilon_solver = ctrl.k_solver;
        ctrl
    }

    /// T-A5: decaying isotropic turbulence. With U = 0, chi = 0 and f_beta =
    /// 1, so the model is `dk/dt = -beta* k omega`, `domega/dt = -beta_0
    /// omega²`: `omega = omega_0/(1 + beta_0 omega_0 t)` and
    /// `k = k_0 (1 + beta_0 omega_0 t)^(-beta*/beta_0)`. 1988's test
    /// (`k_omega.rs`) in shape, repeated at a second beta_0.
    ///
    /// The box is a 4^3 blockgen block with plain patches, not
    /// [`quiet_box`]: that box's `zmin`/`zmax` are `empty` with four cell
    /// layers between them, so the Gauss gradient of a UNIFORM field is not
    /// zero in the layers touching them (the empty faces add nothing to the
    /// sum), and the cross-diffusion, which 1988 does not have, reads it.
    #[test]
    fn decaying_isotropic_turbulence_follows_beta_star_over_beta_0() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };
        let hm = block([4, 4, 4], 1.0)?;
        let mesh = GpuMesh::upload(&gpu, &hm)?;
        let n_cells = hm.n_cells;
        let u = GpuVectorField::zeros(&gpu, &mesh, "U")?;
        let phi = GpuSurfaceScalarField::zeros(&gpu, &mesh, "phi")?;
        let flow = FlowState::new(&u, &phi, 1e-3);
        let no_walls = crate::field_setup::WallFaces::none(hm.n_boundary_faces);
        let no_roughness = crate::field_setup::NutRoughness::none(hm.n_boundary_faces);

        for beta_0 in [0.0708 as Scalar, 0.09] {
            let coeffs = KOmega2006Coeffs { beta_0, ..Default::default() };
            let n_exp = coeffs.decay_exponent();
            let (k0, w0): (Scalar, Scalar) = (1.0, 2.0);
            let t_end: Scalar = 40.0;
            let steps = 2000;
            let dt = t_end / steps as Scalar;

            let mut model = KOmega2006::new(
                &gpu,
                &hm,
                &mesh,
                coeffs,
                decay_controls(dt),
                WallFunctionCoeffs::default(),
                &no_walls,
                &no_roughness,
            )?;
            gpu.write(&mut model.k_mut().f, &vec![k0; n_cells])?;
            gpu.write(&mut model.omega_mut().f, &vec![w0; n_cells])?;
            model.initialise(&gpu, &flow)?;

            for _ in 0..steps / 2 {
                model.correct(&gpu, &flow)?;
            }
            gpu.sync()?;
            let k_half = gpu.download(&model.k().f)?[0];
            let t_half = dt * (steps / 2) as Scalar;
            for _ in steps / 2..steps {
                model.correct(&gpu, &flow)?;
            }
            gpu.sync()?;

            let k_num = gpu.download(&model.k().f)?;
            let w_num = gpu.download(&model.omega().f)?;
            let k_end = k_num[0];
            for (i, &v) in k_num.iter().enumerate() {
                assert!(
                    ((v - k_end).abs() as f64) <= roundoff_tol(1e-12) * k_end as f64,
                    "beta_0 {beta_0}: cell {i} holds k = {v}, cell 0 holds {k_end}"
                );
            }

            let w_exact = w0 / (1.0 + beta_0 * w0 * t_end);
            let w_rel = (w_num[0] - w_exact).abs() / w_exact;
            assert!(
                w_rel < 0.01,
                "beta_0 {beta_0}: omega({t_end}) = {}, analytic {w_exact}, relative {w_rel}",
                w_num[0]
            );
            let k_exact = k0 * (1.0 + beta_0 * w0 * t_end).powf(-n_exp);
            let k_rel = (k_end - k_exact).abs() / k_exact;
            assert!(
                k_rel < 0.02,
                "beta_0 {beta_0}: k({t_end}) = {k_end}, analytic {k_exact}, relative {k_rel}"
            );
            let s_half = 1.0 + beta_0 * w0 * t_half;
            let s_end = 1.0 + beta_0 * w0 * t_end;
            let n_fit = (k_half / k_end).ln() / (s_end / s_half).ln();
            println!(
                "T-A5 beta_0 {beta_0}: omega rel {w_rel:.3e}, k rel {k_rel:.3e}, \
                 fitted exponent {n_fit:.5} against {n_exp:.5}"
            );
            assert!(
                (n_fit - n_exp).abs() < 0.02 * n_exp,
                "beta_0 {beta_0}: fitted decay exponent {n_fit}, model implies {n_exp}"
            );
        }
        Ok(())
    }

    /// T-A6: with 1988's constants, no stress limiter (C_lim = 0), no
    /// cross-diffusion (sigma_do = 0) and f_beta = 1 (num = den = 0) the
    /// equations are 1988's, up to the rounding of gamma (omega/k)(k/omega) P
    /// against gamma P. Five corrects of each on the same frozen shear.
    #[test]
    fn with_1988_constants_and_no_limiter_it_is_k_omega() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };
        let hm = quiet_box();
        let mesh = GpuMesh::upload(&gpu, &hm)?;
        let n = hm.n_cells;
        let mut u = GpuVectorField::zeros(&gpu, &mesh, "U")?;
        let shear = |p: &Vec3| Vec3::new(5.0 * p.y, 0.0, 0.0);
        gpu.write(&mut u.f, &hm.c[..n].iter().map(shear).collect::<Vec<_>>())?;
        gpu.write(&mut u.bf, &hm.b_cf.iter().map(shear).collect::<Vec<_>>())?;
        let phi = GpuSurfaceScalarField::zeros(&gpu, &mesh, "phi")?;
        let flow = FlowState::new(&u, &phi, 1e-3);
        let wf = crate::field_setup::WallFaces::none(hm.n_boundary_faces);
        let rough = crate::field_setup::NutRoughness::none(hm.n_boundary_faces);

        // capture::gates::fixed(1e-3): four fixed sweeps per solve.
        let mut ctrl = TurbulenceControls {
            steady: false,
            delta_t: 1e-3,
            k_relax: 1.0,
            eps_relax: 1.0,
            nut_max_coeff: 1e8,
            ..Default::default()
        };
        ctrl.k_solver.fixed_iters = true;
        ctrl.k_solver.max_iter = 4;
        ctrl.k_solver.report_residuals = false;
        ctrl.epsilon_solver = ctrl.k_solver;

        let c06 = KOmega2006Coeffs {
            beta_star: 0.09,
            beta_0: 0.072,
            gamma: 5.0 / 9.0,
            sigma_k: 0.5,
            sigma_w: 0.5,
            sigma_do: 0.0,
            c_lim: 0.0,
            f_beta_num: 0.0,
            f_beta_den: 0.0,
        };
        let wall = WallFunctionCoeffs::default();
        let mut m06 = KOmega2006::new(&gpu, &hm, &mesh, c06, ctrl, wall, &wf, &rough)?;
        let mut m88 = crate::models::KOmega::new(
            &gpu,
            &hm,
            &mesh,
            crate::models::KOmegaCoeffs::default(),
            ctrl,
            wall,
            &wf,
            &rough,
        )?;
        gpu.write(&mut m06.k_mut().f, &vec![0.05 as Scalar; n])?;
        gpu.write(&mut m06.omega_mut().f, &vec![50.0 as Scalar; n])?;
        gpu.write(&mut m88.k_mut().f, &vec![0.05 as Scalar; n])?;
        gpu.write(&mut m88.omega_mut().f, &vec![50.0 as Scalar; n])?;
        m06.initialise(&gpu, &flow)?;
        m88.initialise(&gpu, &flow)?;
        for _ in 0..5 {
            m06.correct(&gpu, &flow)?;
            m88.correct(&gpu, &flow)?;
        }
        gpu.sync()?;

        let tol = roundoff_tol(1e-10);
        let pairs = [
            ("k", gpu.download(&m06.k().f)?, gpu.download(&m88.k().f)?),
            ("omega", gpu.download(&m06.omega().f)?, gpu.download(&m88.omega().f)?),
            ("nut", gpu.download(&m06.nut().f)?, gpu.download(&m88.nut().f)?),
        ];
        let mut misses = 0usize;
        for (what, a, b) in &pairs {
            let mut worst = 0.0f64;
            for i in 0..n {
                let r = rel(f64::from(a[i]), f64::from(b[i]));
                worst = worst.max(r);
                if r > tol {
                    misses += 1;
                    println!("T-A6 MISS {what} cell {i}: 2006 {:e}, 1988 {:e}, rel {r:.3e}", a[i], b[i]);
                }
            }
            println!("T-A6 {what}: worst relative difference {worst:.3e} (tol {tol:.1e})");
        }
        assert_eq!(misses, 0, "T-A6: {misses} cell value(s) differ from 1988's beyond {tol:e}");
        Ok(())
    }
}
