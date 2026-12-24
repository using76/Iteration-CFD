// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! The machinery every eddy-viscosity RAS closure shares - SPEC-LIT §6.
//!
//! Written from:
//!   Launder & Spalding, *Comput. Methods Appl. Mech. Eng.* 3 (1974) 269-289
//!   Wilcox, *Turbulence Modeling for CFD*, DCW Industries - the 1988 k-omega
//!     form, and §5.4 for the Favre-averaged dilatation terms
//!   Patankar, *Numerical Heat Transfer and Fluid Flow* (1980), §4.2 and §4.9
//!     - the `S = S_u + S_p psi` linearisation and implicit under-relaxation
//!   Jasak (1996) ch. 3 - the discrete operators this assembles from
//!   ofgpu `SPEC-LIT.md` §6, §6.1, §6.2 and §6.4. Everything marked *DESIGN*
//!     there is ours and is labelled as such where it is implemented.
//!   ofgpu `SPEC-LIT.md` §13 - the time scheme every transport equation here
//!     carries, taken from `ddtSchemes` in full rather than reduced to a
//!     steady/transient boolean
//!   Menter, *AIAA J.* 32 (1994) 1598-1605, and Menter, Kuntz & Langtry,
//!     *Turbulence, Heat and Mass Transfer* 4 (2003) - SPEC-LIT §6.3, whose
//!     blended `sigma` is what [`face_diffusivity_cell`] and
//!     [`RasCore::assemble_transport_blended`] exist for
//!   Tucker, *Applied Mathematical Modelling* 22 (1998) 293-305 - SPEC-LIT
//!     §6.6, the Poisson wall distance whose final algebraic step is
//!     [`wall_distance_from_potential`]
//! No GPL-licensed source was consulted.
//!
//! # What is here
//!
//! A turbulence model is two or three scalar transport equations that differ
//! only in their source terms. Everything else - the effective diffusivity on
//! the faces, `ddt + div - laplacian`, the under-relaxation, the wall
//! constraint, the solve, the bound, the boundary refresh - is identical, and
//! lives in [`RasCore`]. `models/k_epsilon.rs` and `models/k_omega.rs` are
//! then almost entirely the sources of SPEC-LIT §6.1 and §6.2, which is what
//! they should be.
//!
//! The production term itself is [`crate::fv::turbulence_production`], next
//! to the gradient operator that makes its argument.
//!
//! # The one shape everything obeys
//!
//! ```text
//! ddt(psi) + div(phi, psi) - laplacian(Gamma_eff, psi) + Sp·psi = Su
//! ```
//!
//! A physical sink on the right-hand side therefore arrives as a **positive**
//! `Sp`, which is the sign that lands on the diagonal and keeps the matrix
//! diagonally dominant - Patankar's rule (§4.2), and what SPEC-LIT §6.1 means
//! by "implicit sinks on the diagonal, so that both quantities stay positive".
//!
//! # No host round-trip
//!
//! Nothing in [`RasCore::assemble_transport`] or [`RasCore::solve_equation`]
//! reads anything back, so a whole outer iteration is a pure sequence of
//! launches and can be captured into a CUDA graph
//! ([`crate::device::Gpu::capture`]) provided the linear solver is in its
//! fixed-iteration mode. [`RasCore::convergence_measure`] is the one function
//! that does touch the host, and it is deliberately not part of an iteration.

use cudarc::driver::{CudaFunction, PushKernelArg};

use crate::device::{cfg_for, DevBuf, Gpu, KernelSet};
use crate::error::{Error, Result};
use crate::field::{GpuScalarField, GpuSurfaceScalarField, GpuVectorField};
use crate::field_ops::FieldKernels;
use crate::fv::{
    div_scheme_weights, fvc_div_surface, fvc_grad_scalar_scheme,
    fvm_div_correction,
    fvm_div_bounded_correction, fvm_div_gauss, fvm_laplacian,
    fvm_laplacian_non_orth_correction, FvKernels,
};
use crate::io::schemes::DivEntry;
use crate::ldu::GpuLduMatrix;
use crate::ldu_ops::{add_boundary_contributions, relax, LduKernels};
use crate::timescheme::{Ddt, DdtScheme};
use crate::mesh::{GpuMesh, HostMesh};
use crate::momentum::BuoyancyForm;
use crate::solver::{
    device_max_mag, SolverControls, SolverKernels, SolverPerformance,
    SolverWorkspace,
};
use crate::wallfunctions::{constrain_wall_cells, WallData, WallFunctionCoeffs};
use crate::wallfunctions::mark_wall_cells;
use crate::{Label, Scalar, Tensor, Vec3};

/// Read from `system/`; defined in [`crate::io::case`] because that is where
/// it is parsed, re-exported here because this is where it is obeyed.
pub use crate::io::case::TurbulenceControls;

// ==========================================================================
//  FlowState
// ==========================================================================

/// The frozen flow a turbulence model is corrected against.
///
/// Three borrows and a number, deliberately: a model must not own the
/// velocity field, because in a coupled run the momentum equation does, and a
/// model that kept its own copy would correct against last iteration's flow
/// without anybody noticing. `Simple::flow_state()` hands one of these out
/// each outer iteration and it lives exactly as long as the call.
///
/// `nu` is the *laminar* kinematic viscosity. The eddy viscosity is the
/// model's own output and is not in here.
pub struct FlowState<'a> {
    pub u: &'a GpuVectorField,
    pub phi: &'a GpuSurfaceScalarField,
    pub nu: Scalar,
}

impl<'a> FlowState<'a> {
    pub fn new(
        u: &'a GpuVectorField,
        phi: &'a GpuSurfaceScalarField,
        nu: Scalar,
    ) -> Self {
        Self { u, phi, nu }
    }
}

// ==========================================================================
//  Kernels
// ==========================================================================

/// Every entry point in `cuda/turbulence.cu`, resolved once.
pub struct TurbKernels {
    gamma_internal: CudaFunction,
    gamma_boundary: CudaFunction,
    gamma_internal_affine: CudaFunction,
    gamma_boundary_affine: CudaFunction,

    nut_k_epsilon: CudaFunction,
    nut_k_omega: CudaFunction,
    nut_boundary: CudaFunction,

    bound_k: CudaFunction,
    bound_epsilon: CudaFunction,
    bound_omega: CudaFunction,

    k_sources: CudaFunction,
    epsilon_sources: CudaFunction,
    k_omega_k_sources: CudaFunction,
    omega_sources: CudaFunction,

    // SPEC-LIT §33 - Launder-Sharma low-Reynolds-number k-epsilon.
    nut_launder_sharma: CudaFunction,
    ls_sqrt_positive: CudaFunction,
    ls_d_term: CudaFunction,
    ls_grad_grad_u_mag_sqr: CudaFunction,
    ls_e_term: CudaFunction,
    ls_epsilon_sources: CudaFunction,

    abs_diff: CudaFunction,
    strain_rate: CudaFunction,
    deviatoric: CudaFunction,
    /// SPEC-LIT §56.2 - the other two invariants of `grad U`. `Omega` is what
    /// Spalart-Allmaras is calibrated on; `F` is what the DES-family
    /// shielding functions read. Neither is `S` and neither is the other.
    vorticity: CudaFunction,
    grad_frobenius: CudaFunction,

    gamma_internal_cell: CudaFunction,
    gamma_boundary_cell: CudaFunction,
    wall_distance: CudaFunction,

    buoyancy_production: CudaFunction,
    /// SPEC-LIT §121.6 - the Boussinesq twin of `buoyancy_production`.
    buoyancy_production_boussinesq: CudaFunction,
    add_buoyancy_k: CudaFunction,
    add_buoyancy_epsilon: CudaFunction,
    add_buoyancy_omega: CudaFunction,
    add_buoyancy_omega_cell: CudaFunction,

    /// SPEC-LIT 139.6 (PAR-12) - the blended diffusivity of a decomposed
    /// run's processor faces, interpolated as an internal face is.
    gamma_coupled_cell: CudaFunction,
}

impl TurbKernels {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        let k = KernelSet::new(gpu, crate::kernels::TURBULENCE)?;
        Ok(Self {
            gamma_internal: k.func("turbGammaInternal")?,
            gamma_boundary: k.func("turbGammaBoundary")?,
            gamma_internal_affine: k.func("turbGammaInternalAffine")?,
            gamma_boundary_affine: k.func("turbGammaBoundaryAffine")?,

            nut_k_epsilon: k.func("turbNutKEpsilon")?,
            nut_k_omega: k.func("turbNutKOmega")?,
            nut_boundary: k.func("turbNutBoundary")?,

            bound_k: k.func("turbBoundK")?,
            bound_epsilon: k.func("turbBoundEpsilon")?,
            bound_omega: k.func("turbBoundOmega")?,

            k_sources: k.func("turbKSources")?,
            epsilon_sources: k.func("turbEpsilonSources")?,
            k_omega_k_sources: k.func("turbKOmegaKSources")?,
            omega_sources: k.func("turbOmegaSources")?,

            nut_launder_sharma: k.func("turbNutLaunderSharma")?,
            ls_sqrt_positive: k.func("turbLsSqrtPositive")?,
            ls_d_term: k.func("turbLsDTerm")?,
            ls_grad_grad_u_mag_sqr: k.func("turbLsGradGradUMagSqr")?,
            ls_e_term: k.func("turbLsETerm")?,
            ls_epsilon_sources: k.func("turbLsEpsilonSources")?,

            abs_diff: k.func("turbAbsDiff")?,
            strain_rate: k.func("turbStrainRateMag")?,
            deviatoric: k.func("turbDeviatoric")?,
            vorticity: k.func("turbVorticityMag")?,
            grad_frobenius: k.func("turbGradFrobenius")?,

            gamma_internal_cell: k.func("turbGammaInternalCell")?,
            gamma_boundary_cell: k.func("turbGammaBoundaryCell")?,
            wall_distance: k.func("turbWallDistance")?,

            buoyancy_production: k.func("turbBuoyancyProduction")?,
            buoyancy_production_boussinesq: k.func("turbBuoyancyProductionBoussinesq")?,
            add_buoyancy_k: k.func("turbAddBuoyancyToK")?,
            add_buoyancy_epsilon: k.func("turbAddBuoyancyToEpsilon")?,
            add_buoyancy_omega: k.func("turbAddBuoyancyToOmega")?,
            add_buoyancy_omega_cell: k.func("turbAddBuoyancyToOmegaCell")?,

            gamma_coupled_cell: k.func("turbGammaCoupledCell")?,
        })
    }
}

fn expect_len<T>(buf: &DevBuf<T>, want: usize, what: &str) -> Result<()> {
    if buf.len() == want {
        Ok(())
    } else {
        Err(Error::Config(format!(
            "turbulence: `{what}` has {} elements, expected {want}",
            buf.len()
        )))
    }
}

/// SPEC-LIT 139.5 (PAR-11): `nut.f` may be the bare `n_cells` buffer a
/// serial run always had, or the 139.1 halo-carrying cell buffer
/// (`n_local`) a decomposed `ScalarTransport` carries - RasCore's own `nut`
/// has carried the halo since 139.1. Both index exactly the cells the
/// kernels read: owned cells on the internal faces, `bf` on the boundary
/// ones, so the halo room is admitted and never read.
fn expect_nut_cells(nut_f: &DevBuf<Scalar>, m: &GpuMesh) -> Result<()> {
    if nut_f.len() == m.n_local() {
        return Ok(());
    }
    expect_len(nut_f, m.n_cells, "nut.f")
}

// ==========================================================================
//  Launchers
// ==========================================================================

/// `Gamma_eff·|Sf| = (nu + nu_t/sigma)·|Sf|` on every face.
///
/// The product rather than the bare diffusivity, because that is what
/// [`fvm_laplacian`] takes - see its signature in `src/fv.rs`, where the
/// reason is set out.
#[allow(clippy::too_many_arguments)]
pub fn face_diffusivity(
    gpu: &Gpu,
    k: &TurbKernels,
    gamma: &mut DevBuf<Scalar>,
    b_gamma: &mut DevBuf<Scalar>,
    nut: &GpuScalarField,
    m: &GpuMesh,
    nu: Scalar,
    r_sigma: Scalar,
) -> Result<()> {
    expect_len(gamma, m.n_internal_faces, "gamma")?;
    expect_len(b_gamma, m.n_boundary_faces, "b_gamma")?;
    expect_nut_cells(&nut.f, m)?;
    expect_len(&nut.bf, m.n_boundary_faces, "nut.bf")?;

    if m.n_internal_faces > 0 {
        let n = m.n_internal_faces;
        let nl = n as Label;
        let f = k.gamma_internal.clone();
        unsafe {
            gpu.stream()
                .launch_builder(&f)
                .arg(gamma)
                .arg(&nut.f)
                .arg(&m.weights)
                .arg(&m.mag_sf)
                .arg(&m.owner)
                .arg(&m.neighbour)
                .arg(&nu)
                .arg(&r_sigma)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
    }

    if m.n_boundary_faces > 0 {
        let n = m.n_boundary_faces;
        let nl = n as Label;
        let f = k.gamma_boundary.clone();
        unsafe {
            gpu.stream()
                .launch_builder(&f)
                .arg(b_gamma)
                .arg(&nut.bf)
                .arg(&m.b_mag_sf)
                .arg(&nu)
                .arg(&r_sigma)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
    }

    Ok(())
}

/// `Gamma_eff·|Sf| = (a·nu + b·nu_t)·|Sf|` on every face - SPEC-LIT §41.2.
///
/// [`face_diffusivity`] generalised so that the molecular part carries its own
/// coefficient. RNG k-epsilon (SPEC-LIT §41) needs `alpha (nu + nu_t)`, where
/// the inverse Prandtl number multiplies the EFFECTIVE viscosity rather than
/// the turbulent one; folding `alpha` into `r_sigma` would give
/// `nu + alpha nu_t`, which is wrong in the first cell off a wall and silently
/// so.
///
/// `face_diffusivity(r_sigma)` is exactly this with `a = 1`, and
/// multiplication by an exact `1.0` is exact in IEEE-754, so the two agree bit
/// for bit - `tests::the_affine_diffusivity_reduces_to_the_plain_one_bitwise`
/// measures that rather than assuming it. §40 calls this with `(1, 1/sigma)`
/// and §41 with `(alpha, alpha)`: one kernel, two callers.
#[allow(clippy::too_many_arguments)]
pub fn face_diffusivity_affine(
    gpu: &Gpu,
    k: &TurbKernels,
    gamma: &mut DevBuf<Scalar>,
    b_gamma: &mut DevBuf<Scalar>,
    nut: &GpuScalarField,
    m: &GpuMesh,
    nu: Scalar,
    a: Scalar,
    b: Scalar,
) -> Result<()> {
    expect_len(gamma, m.n_internal_faces, "gamma")?;
    expect_len(b_gamma, m.n_boundary_faces, "b_gamma")?;
    expect_nut_cells(&nut.f, m)?;
    expect_len(&nut.bf, m.n_boundary_faces, "nut.bf")?;

    if m.n_internal_faces > 0 {
        let n = m.n_internal_faces;
        let nl = n as Label;
        let f = k.gamma_internal_affine.clone();
        unsafe {
            gpu.stream()
                .launch_builder(&f)
                .arg(gamma)
                .arg(&nut.f)
                .arg(&m.weights)
                .arg(&m.mag_sf)
                .arg(&m.owner)
                .arg(&m.neighbour)
                .arg(&nu)
                .arg(&a)
                .arg(&b)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
    }

    if m.n_boundary_faces > 0 {
        let n = m.n_boundary_faces;
        let nl = n as Label;
        let f = k.gamma_boundary_affine.clone();
        unsafe {
            gpu.stream()
                .launch_builder(&f)
                .arg(b_gamma)
                .arg(&nut.bf)
                .arg(&m.b_mag_sf)
                .arg(&nu)
                .arg(&a)
                .arg(&b)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
    }

    Ok(())
}

/// `Gamma_eff·|Sf| = (nu + sigma_P·nu_t)·|Sf|` with `sigma` read **per cell**.
///
/// [`face_diffusivity`] with a field where it takes a constant. SST blends
/// `sigma_k` and `sigma_omega` between two coefficient sets with `F1`
/// (SPEC-LIT §6.3), so its diffusivity multiplier varies from cell to cell and
/// the constant form cannot express it.
///
/// The two must agree exactly when `r_sigma` happens to be uniform - they are
/// the same expression in the same multiplication order - and
/// `tests::blended_diffusivity_matches_the_uniform_one` measures that they do.
#[allow(clippy::too_many_arguments)]
pub fn face_diffusivity_cell(
    gpu: &Gpu,
    k: &TurbKernels,
    gamma: &mut DevBuf<Scalar>,
    b_gamma: &mut DevBuf<Scalar>,
    nut: &GpuScalarField,
    r_sigma: &DevBuf<Scalar>,
    m: &GpuMesh,
    nu: Scalar,
) -> Result<()> {
    expect_len(gamma, m.n_internal_faces, "gamma")?;
    expect_len(b_gamma, m.n_boundary_faces, "b_gamma")?;
    expect_nut_cells(&nut.f, m)?;
    expect_len(&nut.bf, m.n_boundary_faces, "nut.bf")?;
    // SPEC-LIT 139.6 (PAR-12): on a part the multiplier may be the
    // exchanged `n_local` room (RasCore::assemble_transport_blended passes
    // it); this pass reads owned cells only - a part's internal faces join
    // two owned cells - and the processor faces read the room's halo in
    // face_diffusivity_coupled_cell. A whole mesh has `n_local == n_cells`
    // and passes what it always passed.
    if r_sigma.len() != m.n_local() {
        expect_len(r_sigma, m.n_cells, "r_sigma")?;
    }

    if m.n_internal_faces > 0 {
        let n = m.n_internal_faces;
        let nl = n as Label;
        let f = k.gamma_internal_cell.clone();
        unsafe {
            gpu.stream()
                .launch_builder(&f)
                .arg(gamma)
                .arg(&nut.f)
                .arg(r_sigma)
                .arg(&m.weights)
                .arg(&m.mag_sf)
                .arg(&m.owner)
                .arg(&m.neighbour)
                .arg(&nu)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
    }

    if m.n_boundary_faces > 0 {
        let n = m.n_boundary_faces;
        let nl = n as Label;
        let f = k.gamma_boundary_cell.clone();
        unsafe {
            gpu.stream()
                .launch_builder(&f)
                .arg(b_gamma)
                .arg(&nut.bf)
                .arg(r_sigma)
                .arg(&m.b_face_cells)
                .arg(&m.b_mag_sf)
                .arg(&nu)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
    }

    Ok(())
}

/// SPEC-LIT 139.6 (PAR-12): the blended `Gamma_eff·|Sf|` on the LISTED
/// boundary faces - a decomposed run's processor faces - interpolated as an
/// INTERNAL face is, from the two cells the face couples.
///
/// [`face_diffusivity_cell`]'s boundary pass (`turbGammaBoundaryCell`) takes
/// the OWNER's `rSigma`; on a processor face the other cell belongs to another
/// rank and carries its own blending factor, so where the factor varies (SST's
/// `F1`) the owner-only value is wrong at O(1e-3), not round-off. This is
/// `turbGammaInternalCell`'s expression evaluated over the listed faces, the
/// neighbour's `nut` and `r_sigma` read at the halo cell the exchange has
/// filled. `r_sigma` is therefore the `n_local` HALO-CARRYING buffer, not the
/// `n_cells` one the internal pass reads - and the caller runs this AFTER
/// [`face_diffusivity_cell`], overwriting the processor faces' entries only.
///
/// k-epsilon's constant sigma makes the owner-only value algebraically equal
/// to the interpolated one, so nothing calls this there.
#[allow(clippy::too_many_arguments)]
pub fn face_diffusivity_coupled_cell(
    gpu: &Gpu,
    k: &TurbKernels,
    b_gamma: &mut DevBuf<Scalar>,
    nut: &GpuScalarField,
    r_sigma: &DevBuf<Scalar>,
    faces: &DevBuf<Label>,
    n_faces: usize,
    m: &GpuMesh,
    nu: Scalar,
) -> Result<()> {
    expect_len(b_gamma, m.n_boundary_faces, "b_gamma")?;
    expect_nut_cells(&nut.f, m)?;
    expect_len(r_sigma, m.n_local(), "r_sigma")?;
    if n_faces == 0 {
        return Ok(());
    }
    expect_len(faces, n_faces, "faces")?;

    let nl = n_faces as Label;
    let f = k.gamma_coupled_cell.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(b_gamma)
            .arg(&nut.f)
            .arg(r_sigma)
            .arg(&m.b_face_cells)
            .arg(&m.b_nbr_cell)
            .arg(&m.b_weights)
            .arg(&m.b_mag_sf)
            .arg(faces)
            .arg(&nu)
            .arg(&nl)
            .launch(cfg_for(n_faces))?;
    }
    Ok(())
}

/// `y = -|grad phi| + sqrt(|grad phi|² + 2 phi)` - the algebraic half of
/// Tucker's (1998) wall distance, SPEC-LIT §6.6.
///
/// The Poisson half is [`crate::walldistance::wall_distance`], which is where
/// the whole procedure and its boundary conditions are documented; this is
/// only the per-cell arithmetic that turns the potential into a length.
pub fn wall_distance_from_potential(
    gpu: &Gpu,
    kern: &TurbKernels,
    y: &mut DevBuf<Scalar>,
    grad_phi: &DevBuf<Vec3>,
    phi: &DevBuf<Scalar>,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    expect_len(y, n, "y")?;
    expect_len(grad_phi, n, "grad_phi")?;
    expect_len(phi, n, "phi")?;

    let nl = n as Label;
    let f = kern.wall_distance.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(y)
            .arg(grad_phi)
            .arg(phi)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// `nu_t = C_mu k²/epsilon`, capped at `nut_max` (Launder & Spalding 1974;
/// the cap is *DESIGN*, SPEC-LIT §6.1).
pub fn nut_k_epsilon(
    gpu: &Gpu,
    kern: &TurbKernels,
    nut: &mut DevBuf<Scalar>,
    k: &DevBuf<Scalar>,
    epsilon: &DevBuf<Scalar>,
    cmu: Scalar,
    nut_max: Scalar,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = kern.nut_k_epsilon.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(nut)
            .arg(k)
            .arg(epsilon)
            .arg(&cmu)
            .arg(&nut_max)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// `nu_t = k/omega`, capped at `nut_max` (Wilcox 1988).
pub fn nut_k_omega(
    gpu: &Gpu,
    kern: &TurbKernels,
    nut: &mut DevBuf<Scalar>,
    k: &DevBuf<Scalar>,
    omega: &DevBuf<Scalar>,
    nut_max: Scalar,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = kern.nut_k_omega.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(nut)
            .arg(k)
            .arg(omega)
            .arg(&nut_max)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// Zero-gradient `nu_t` on every boundary face whose value the model owns.
///
/// Wall faces are among them and are overwritten immediately afterwards by
/// [`WallData::update_nut`]; this is what gives every *other* calculated face
/// a defined value instead of whatever the buffer last held.
pub fn nut_boundary(
    gpu: &Gpu,
    kern: &TurbKernels,
    nut: &mut GpuScalarField,
    m: &GpuMesh,
) -> Result<()> {
    let n = m.n_boundary_faces;
    if n == 0 {
        return Ok(());
    }
    expect_len(&nut.bf, n, "nut.bf")?;
    expect_nut_cells(&nut.f, m)?;

    let nl = n as Label;
    let f = kern.nut_boundary.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(&mut nut.bf)
            .arg(&nut.f)
            .arg(&m.b_face_cells)
            .arg(&nut.bc_kind)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// `k <- max(k, k_min)` (*DESIGN*, SPEC-LIT §6.1).
pub fn bound_k(
    gpu: &Gpu,
    kern: &TurbKernels,
    k: &mut DevBuf<Scalar>,
    k_min: Scalar,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = kern.bound_k.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(k)
            .arg(&k_min)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// `epsilon <- max(epsilon, eps_min, C_mu k²/nut_max)` (*DESIGN*, SPEC-LIT
/// §6.1): bound the field that produces `nu_t` rather than clipping `nu_t`,
/// so the two cannot disagree.
#[allow(clippy::too_many_arguments)]
pub fn bound_epsilon(
    gpu: &Gpu,
    kern: &TurbKernels,
    epsilon: &mut DevBuf<Scalar>,
    k: &DevBuf<Scalar>,
    cmu: Scalar,
    nut_max: Scalar,
    eps_min: Scalar,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = kern.bound_epsilon.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(epsilon)
            .arg(k)
            .arg(&cmu)
            .arg(&nut_max)
            .arg(&eps_min)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// `omega <- max(omega, omega_min, k/nut_max)` (*DESIGN*, SPEC-LIT §6.1
/// applied to the omega form).
pub fn bound_omega(
    gpu: &Gpu,
    kern: &TurbKernels,
    omega: &mut DevBuf<Scalar>,
    k: &DevBuf<Scalar>,
    nut_max: Scalar,
    omega_min: Scalar,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = kern.bound_omega.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(omega)
            .arg(k)
            .arg(&nut_max)
            .arg(&omega_min)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

// ==========================================================================
//  Buoyancy production - SPEC-LIT §17
// ==========================================================================

/// Which convention the `epsilon` equation's `C_3` follows.
///
/// SPEC-LIT §17 calls this "the one genuinely unsettled constant" and gives
/// two conventions. *DESIGN*: the default is [`C3Mode::Henkes`], as §17 asks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum C3Mode {
    /// A number the case supplied. `0` is the other convention §17 names:
    /// leave `G_b` out of the `epsilon` equation entirely.
    Constant(Scalar),
    /// `C_3 = tanh |u_parallel_to_g / u_normal|` - Henkes, van der Vlugt &
    /// Hoogendoorn (1991). Goes to 1 in a vertical shear layer (a plume) and
    /// to 0 in a horizontal one.
    Henkes,
}

impl Default for C3Mode {
    fn default() -> Self {
        C3Mode::Henkes
    }
}

impl C3Mode {
    /// `(mode, constant)` as the kernel takes them.
    fn as_args(self) -> (Label, Scalar) {
        match self {
            C3Mode::Constant(v) => (0, v),
            C3Mode::Henkes => (1, 0.0),
        }
    }

    pub fn describe(self) -> String {
        match self {
            C3Mode::Constant(v) if v == 0.0 => {
                "C3 = 0 (G_b left out of the epsilon equation)".to_string()
            }
            C3Mode::Constant(v) => format!("C3 = {v} (constant, from the case)"),
            C3Mode::Henkes => "C3 = tanh|u_par/u_norm| (Henkes et al. 1991)".to_string(),
        }
    }
}

/// Everything the buoyancy production term needs that is not a field.
///
/// Written from Rodi, *J. Geophys. Res.* 92 (1987) 5305-5328 and Henkes, van
/// der Vlugt & Hoogendoorn, *Int. J. Heat Mass Transfer* 34 (1991) 377-388,
/// via SPEC-LIT §17.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuoyancyProduction {
    /// Gravity, as `constant/g` carries it.
    pub g: Vec3,
    /// Turbulent Prandtl number for heat. SPEC-LIT §17 gives 0.85.
    pub prt: Scalar,
    pub c3: C3Mode,
    /// Include the STABLE branch (`G_b < 0`) in the `epsilon` equation as well
    /// as in `k`. *DESIGN*: off, which is the combination §17 describes as
    /// usual. `k` always gets both branches.
    pub epsilon_stable_branch: bool,
    /// Absolute-temperature floor for the `1/T` in the term. Not a physical
    /// constant - a guard, so a zero in the temperature field announces itself
    /// as a wrong answer rather than as a NaN.
    ///
    /// Only the density-ratio form reads it: (121.6) has no divide and no
    /// floor, so a Boussinesq [`Self::form`] ignores it entirely.
    pub t_min: Scalar,
    /// Which density law the term follows - SPEC-LIT §17 or §121.6. The
    /// default `DensityRatio` divides by the local `T` behind the floor
    /// `t_min`; `Boussinesq { beta }` evaluates
    /// `G_b = beta (nu_t/Pr_t) g·grad(T)`, which reads no temperature at
    /// all, so `t_min` is unused under it.
    pub form: BuoyancyForm,
}

impl Default for BuoyancyProduction {
    fn default() -> Self {
        Self {
            g: Vec3::new(0.0, 0.0, 0.0),
            prt: 0.85,
            c3: C3Mode::default(),
            epsilon_stable_branch: false,
            t_min: 1.0,
            form: BuoyancyForm::DensityRatio,
        }
    }
}

impl BuoyancyProduction {
    /// Is there any gravity for the term to work with? A zero `g` makes `G_b`
    /// identically zero, so the whole term can be skipped.
    pub fn is_active(&self) -> bool {
        self.g.mag() > 0.0
    }

    pub fn validate(&self) -> Result<()> {
        if !(self.prt > 0.0) {
            return Err(Error::Config(format!(
                "Prt is {}; the turbulent Prandtl number divides the eddy \
                 viscosity and must be positive (SPEC-LIT §17)",
                self.prt
            )));
        }
        if let C3Mode::Constant(v) = self.c3 {
            if !v.is_finite() {
                return Err(Error::Config(format!("C3 is {v}")));
            }
        }
        // SPEC-LIT §121.6: `Momentum::new` refuses a non-finite beta by name
        // for the same reason - there is no floor downstream to catch it.
        if let BuoyancyForm::Boussinesq { beta } = self.form {
            if !beta.is_finite() {
                return Err(Error::Config(format!(
                    "beta is {beta}; the Boussinesq thermal expansion \
                     coefficient must be finite (SPEC-LIT §121.6)"
                )));
            }
        }
        Ok(())
    }
}

/// `G_b = (nu_t/Pr_t) g·grad(T)/T` and, alongside it, `C_3` per cell.
///
/// SPEC-LIT §17. `grad_t` must be the gradient of the SAME temperature field
/// `t`, evaluated with its boundary values up to date - the term is a product
/// of the two and a stale gradient is a wrong sign waiting to happen.
///
/// The sign is the whole point: with `g` pointing down and `grad(T)` up -
/// stable stratification - `g·grad(T) < 0` and `G_b < 0`, so buoyancy
/// destroys turbulence. `tests::buoyancy_production_sign` pins it.
///
/// SPEC-LIT §121.6 offers the Boussinesq form
/// `G_b = beta (nu_t/Pr_t) g·grad(T)` beside it, selected by `b.form`:
/// `DensityRatio` launches §17's kernel with its argument list unchanged -
/// `t` and the floor `t_min` included - so every existing run is bit for bit
/// what it always was; `Boussinesq { beta }` launches
/// `turbBuoyancyProductionBoussinesq`, which takes `beta` instead and does
/// not read `t` at all. Both compute `C_3` the same way, bit for bit.
#[allow(clippy::too_many_arguments)]
pub fn buoyancy_production(
    gpu: &Gpu,
    kern: &TurbKernels,
    gb: &mut DevBuf<Scalar>,
    c3: &mut DevBuf<Scalar>,
    nut: &DevBuf<Scalar>,
    grad_t: &DevBuf<Vec3>,
    t: &DevBuf<Scalar>,
    u: &DevBuf<Vec3>,
    b: &BuoyancyProduction,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let (mode, c3c) = b.c3.as_args();
    let r_prt = 1.0 / b.prt;
    let (gx, gy, gz) = (b.g.x, b.g.y, b.g.z);

    match b.form {
        BuoyancyForm::DensityRatio => {
            // SPEC-LIT §17, the launch exactly as it has always been.
            let t_min = b.t_min;
            let f = kern.buoyancy_production.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(gb)
                    .arg(c3)
                    .arg(nut)
                    .arg(grad_t)
                    .arg(t)
                    .arg(u)
                    .arg(&gx)
                    .arg(&gy)
                    .arg(&gz)
                    .arg(&r_prt)
                    .arg(&mode)
                    .arg(&c3c)
                    .arg(&t_min)
                    .arg(&nl)
                    .launch(cfg_for(n))?;
            }
        }
        BuoyancyForm::Boussinesq { beta } => {
            // SPEC-LIT §121.6 - same G_b buffer, same C_3, no `t`.
            let f = kern.buoyancy_production_boussinesq.clone();
            unsafe {
                gpu.stream()
                    .launch_builder(&f)
                    .arg(gb)
                    .arg(c3)
                    .arg(nut)
                    .arg(grad_t)
                    .arg(u)
                    .arg(&gx)
                    .arg(&gy)
                    .arg(&gz)
                    .arg(&r_prt)
                    .arg(&beta)
                    .arg(&mode)
                    .arg(&c3c)
                    .arg(&nl)
                    .launch(cfg_for(n))?;
            }
        }
    }
    Ok(())
}

/// Add `G_b` to the `k` equation's linearised sources, both signs
/// (SPEC-LIT §17).
///
/// ACCUMULATES: call after [`k_sources`], which writes `sp` outright.
#[allow(clippy::too_many_arguments)]
pub fn add_buoyancy_to_k(
    gpu: &Gpu,
    kern: &TurbKernels,
    su: &mut DevBuf<Scalar>,
    sp: &mut DevBuf<Scalar>,
    gb: &DevBuf<Scalar>,
    k: &DevBuf<Scalar>,
    k_min: Scalar,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = kern.add_buoyancy_k.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(su)
            .arg(sp)
            .arg(gb)
            .arg(k)
            .arg(&k_min)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// Add `C_1 (eps/k) C_3 G_b` to the `epsilon` equation's sources
/// (SPEC-LIT §17). ACCUMULATES; call after [`epsilon_sources`].
#[allow(clippy::too_many_arguments)]
pub fn add_buoyancy_to_epsilon(
    gpu: &Gpu,
    kern: &TurbKernels,
    su: &mut DevBuf<Scalar>,
    sp: &mut DevBuf<Scalar>,
    gb: &DevBuf<Scalar>,
    c3: &DevBuf<Scalar>,
    k: &DevBuf<Scalar>,
    epsilon: &DevBuf<Scalar>,
    c1: Scalar,
    k_min: Scalar,
    stable_branch: bool,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let sb: Label = if stable_branch { 1 } else { 0 };
    let f = kern.add_buoyancy_epsilon.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(su)
            .arg(sp)
            .arg(gb)
            .arg(c3)
            .arg(k)
            .arg(epsilon)
            .arg(&c1)
            .arg(&k_min)
            .arg(&sb)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// Add `(gamma/nu_t) G_b` to the `omega` equation's sources (SPEC-LIT §17).
/// ACCUMULATES; call after [`omega_sources`].
#[allow(clippy::too_many_arguments)]
pub fn add_buoyancy_to_omega(
    gpu: &Gpu,
    kern: &TurbKernels,
    su: &mut DevBuf<Scalar>,
    sp: &mut DevBuf<Scalar>,
    gb: &DevBuf<Scalar>,
    nut: &DevBuf<Scalar>,
    omega: &DevBuf<Scalar>,
    gamma: Scalar,
    nut_min: Scalar,
    stable_branch: bool,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let sb: Label = if stable_branch { 1 } else { 0 };
    let f = kern.add_buoyancy_omega.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(su)
            .arg(sp)
            .arg(gb)
            .arg(nut)
            .arg(omega)
            .arg(&gamma)
            .arg(&nut_min)
            .arg(&sb)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// [`add_buoyancy_to_omega`] with `gamma` read per cell rather than as one
/// constant - SPEC-LIT §17 and §30.2. SST blends `gamma` between its two
/// coefficient sets with `F1` (SPEC-LIT §6.3), so the production route
/// `(gamma/nu_t) G_b` needs the same blended field the shear production
/// already reads, not the single k-omega `gamma`.
#[allow(clippy::too_many_arguments)]
pub fn add_buoyancy_to_omega_cell(
    gpu: &Gpu,
    kern: &TurbKernels,
    su: &mut DevBuf<Scalar>,
    sp: &mut DevBuf<Scalar>,
    gb: &DevBuf<Scalar>,
    nut: &DevBuf<Scalar>,
    omega: &DevBuf<Scalar>,
    gamma: &DevBuf<Scalar>,
    nut_min: Scalar,
    stable_branch: bool,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let sb: Label = if stable_branch { 1 } else { 0 };
    let f = kern.add_buoyancy_omega_cell.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(su)
            .arg(sp)
            .arg(gb)
            .arg(nut)
            .arg(omega)
            .arg(gamma)
            .arg(&nut_min)
            .arg(&sb)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// `Sp = epsilon/k`, `Susp = (2/3)∇·u` - the k equation's sinks
/// (SPEC-LIT §6.1).
#[allow(clippy::too_many_arguments)]
pub fn k_sources(
    gpu: &Gpu,
    kern: &TurbKernels,
    sp: &mut DevBuf<Scalar>,
    susp: &mut DevBuf<Scalar>,
    k: &DevBuf<Scalar>,
    epsilon: &DevBuf<Scalar>,
    div_u: &DevBuf<Scalar>,
    k_min: Scalar,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = kern.k_sources.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(sp)
            .arg(susp)
            .arg(k)
            .arg(epsilon)
            .arg(div_u)
            .arg(&k_min)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// `Su = C_1 (eps/k) G`, `Sp = C_2 eps/k`, `Susp = (2/3 C_1 - C_3)∇·u`
/// (SPEC-LIT §6.1).
#[allow(clippy::too_many_arguments)]
pub fn epsilon_sources(
    gpu: &Gpu,
    kern: &TurbKernels,
    su: &mut DevBuf<Scalar>,
    sp: &mut DevBuf<Scalar>,
    susp: &mut DevBuf<Scalar>,
    g: &DevBuf<Scalar>,
    k: &DevBuf<Scalar>,
    epsilon: &DevBuf<Scalar>,
    div_u: &DevBuf<Scalar>,
    c1: Scalar,
    c2: Scalar,
    c3: Scalar,
    k_min: Scalar,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = kern.epsilon_sources.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(su)
            .arg(sp)
            .arg(susp)
            .arg(g)
            .arg(k)
            .arg(epsilon)
            .arg(div_u)
            .arg(&c1)
            .arg(&c2)
            .arg(&c3)
            .arg(&k_min)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// `Sp = beta*·omega`, `Susp = (2/3)∇·u` - the k equation of the k-omega
/// model (SPEC-LIT §6.2).
#[allow(clippy::too_many_arguments)]
pub fn k_omega_k_sources(
    gpu: &Gpu,
    kern: &TurbKernels,
    sp: &mut DevBuf<Scalar>,
    susp: &mut DevBuf<Scalar>,
    omega: &DevBuf<Scalar>,
    div_u: &DevBuf<Scalar>,
    beta_star: Scalar,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = kern.k_omega_k_sources.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(sp)
            .arg(susp)
            .arg(omega)
            .arg(div_u)
            .arg(&beta_star)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// `Su = gamma (omega/k) G`, `Sp = beta·omega` (SPEC-LIT §6.2).
#[allow(clippy::too_many_arguments)]
pub fn omega_sources(
    gpu: &Gpu,
    kern: &TurbKernels,
    su: &mut DevBuf<Scalar>,
    sp: &mut DevBuf<Scalar>,
    g: &DevBuf<Scalar>,
    k: &DevBuf<Scalar>,
    omega: &DevBuf<Scalar>,
    gamma: Scalar,
    beta: Scalar,
    k_min: Scalar,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = kern.omega_sources.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(su)
            .arg(sp)
            .arg(g)
            .arg(k)
            .arg(omega)
            .arg(&gamma)
            .arg(&beta)
            .arg(&k_min)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

// ==========================================================================
//  SPEC-LIT §33 - Launder-Sharma low-Reynolds-number k-epsilon
// ==========================================================================

/// `nu_t = C_mu f_mu k²/epsilon_tilde`, capped at `nut_max` - Launder &
/// Sharma (1974), SPEC-LIT §33.1. `f_mu` is computed inline from
/// `Re_t = k²/(nu epsilon_tilde)`; [`models::launder_sharma::f_mu`] is the
/// same formula on the host, for the analytic limits SPEC-LIT §33.3 asks
/// for.
#[allow(clippy::too_many_arguments)]
pub fn nut_launder_sharma(
    gpu: &Gpu,
    kern: &TurbKernels,
    nut: &mut DevBuf<Scalar>,
    k: &DevBuf<Scalar>,
    epsilon_tilde: &DevBuf<Scalar>,
    nu: Scalar,
    cmu: Scalar,
    nut_max: Scalar,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = kern.nut_launder_sharma.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(nut)
            .arg(k)
            .arg(epsilon_tilde)
            .arg(&nu)
            .arg(&cmu)
            .arg(&nut_max)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// `out[i] = sqrt(max(in[i], 0))`, elementwise - the scratch `sqrt(k)` field
/// SPEC-LIT §33.1's `D` term is gradiented from. Call once for the interior
/// (`n = mesh.n_cells`) and once for the boundary faces
/// (`n = mesh.n_boundary_faces`); the two calls are what fill in a
/// [`crate::field::GpuScalarField`]'s `.f` and `.bf` so
/// [`crate::fv::fvc_grad_scalar`] can be handed it directly.
pub fn ls_sqrt_positive(
    gpu: &Gpu,
    kern: &TurbKernels,
    out: &mut DevBuf<Scalar>,
    input: &DevBuf<Scalar>,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = kern.ls_sqrt_positive.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(out)
            .arg(input)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// `D = 2 nu |grad(sqrt k)|²` (SPEC-LIT §33.1) - the extra sink the
/// `epsilon -> epsilon_tilde` substitution leaves in the `k` equation.
pub fn ls_d_term(
    gpu: &Gpu,
    kern: &TurbKernels,
    d: &mut DevBuf<Scalar>,
    grad_sqrt_k: &DevBuf<Vec3>,
    nu: Scalar,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = kern.ls_d_term.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(d)
            .arg(grad_sqrt_k)
            .arg(&nu)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// `|grad(grad U)|²` (SPEC-LIT §33.1's *DESIGN* note) - the Gauss gradient of
/// the already-computed cell velocity-gradient tensor `grad_u`, specialised
/// to the scalar magnitude the `E` term needs. See `turbLsGradGradUMagSqr`
/// in `cuda/turbulence.cu` for the boundary treatment (`grad U` carries no
/// boundary field of its own, so the boundary contribution extrapolates the
/// owner cell's gradient) and the cost this pays once per outer iteration.
#[allow(clippy::too_many_arguments)]
pub fn ls_grad_grad_u_mag_sqr(
    gpu: &Gpu,
    kern: &TurbKernels,
    out: &mut DevBuf<Scalar>,
    grad_u: &DevBuf<Tensor>,
    m: &GpuMesh,
) -> Result<()> {
    let n = m.n_cells;
    // The PAR-09 room (SPEC-LIT 139.6): the per-cell buffers of the SST
    // blend allocate at `n_local` on a part, and the kernels thread the `n`
    // owned cells only, so the room is admitted and never read. A whole
    // mesh has `n_local == n_cells` and passes what it always passed.
    if out.len() < n {
        expect_len(out, n, "out")?;
    }
    if grad_u.len() < n {
        expect_len(grad_u, n, "grad_u")?;
    }
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = kern.ls_grad_grad_u_mag_sqr.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(out)
            .arg(grad_u)
            .arg(&m.weights)
            .arg(&m.sf)
            .arg(&m.b_sf)
            .arg(&m.v)
            .arg(&m.owner)
            .arg(&m.neighbour)
            .arg(&m.b_face_cells)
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

/// `E = 2 nu nu_t |grad(grad U)|²` (SPEC-LIT §33.1). `nut` is the PREVIOUS
/// outer iteration's eddy viscosity - the same production-term lag every
/// source in this module uses for `G`.
pub fn ls_e_term(
    gpu: &Gpu,
    kern: &TurbKernels,
    e: &mut DevBuf<Scalar>,
    grad_grad_u_mag_sqr: &DevBuf<Scalar>,
    nut: &DevBuf<Scalar>,
    nu: Scalar,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = kern.ls_e_term.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(e)
            .arg(grad_grad_u_mag_sqr)
            .arg(nut)
            .arg(&nu)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// `Su = C_1 (e~/k) G + E`, `Sp = C_2 f_2 e~/k` - the `epsilon_tilde`
/// equation's sources (SPEC-LIT §33.1). No dilatation `susp` term: §33.1
/// gives none for this model, unlike §6.1's Favre-averaged extension.
#[allow(clippy::too_many_arguments)]
pub fn ls_epsilon_sources(
    gpu: &Gpu,
    kern: &TurbKernels,
    su: &mut DevBuf<Scalar>,
    sp: &mut DevBuf<Scalar>,
    g: &DevBuf<Scalar>,
    k: &DevBuf<Scalar>,
    epsilon_tilde: &DevBuf<Scalar>,
    e_term: &DevBuf<Scalar>,
    nu: Scalar,
    c1: Scalar,
    c2: Scalar,
    k_min: Scalar,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = kern.ls_epsilon_sources.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(su)
            .arg(sp)
            .arg(g)
            .arg(k)
            .arg(epsilon_tilde)
            .arg(e_term)
            .arg(&nu)
            .arg(&c1)
            .arg(&c2)
            .arg(&k_min)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// `out = |a - b|`.
pub fn abs_diff(
    gpu: &Gpu,
    kern: &TurbKernels,
    out: &mut DevBuf<Scalar>,
    a: &DevBuf<Scalar>,
    b: &DevBuf<Scalar>,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    let f = kern.abs_diff.clone();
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

/// `sqrt(2 |symm(grad U)|²)`, the strain-rate magnitude. Unused by the two
/// models here - both take their production from
/// [`crate::fv::turbulence_production`] - but it is what an SST `nu_t`
/// limiter and every LES delta need (SPEC-LIT §6.3, §6.5).
pub fn strain_rate_mag(
    gpu: &Gpu,
    kern: &TurbKernels,
    out: &mut DevBuf<Scalar>,
    grad_u: &DevBuf<Tensor>,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    // The PAR-09 room (SPEC-LIT 139.6): the per-cell buffers of the SST
    // blend allocate at `n_local` on a part, and the kernels thread the `n`
    // owned cells only, so the room is admitted and never read. A whole
    // mesh has `n_local == n_cells` and passes what it always passed.
    if out.len() < n {
        expect_len(out, n, "out")?;
    }
    if grad_u.len() < n {
        expect_len(grad_u, n, "grad_u")?;
    }

    let nl = n as Label;
    let f = kern.strain_rate.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(out)
            .arg(grad_u)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// `grad U - tr(grad U)/3 I`, in place - SPEC-LIT 20.6.
fn deviatoric(gpu: &Gpu, kern: &TurbKernels, grad_u: &mut DevBuf<Tensor>, n: usize) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let nl = n as Label;
    unsafe {
        gpu.stream().launch_builder(&kern.deviatoric).arg(grad_u).arg(&nl).launch(cfg_for(n))?;
    }
    Ok(())
}

/// `sqrt(2 |skew(grad U)|²)`, the vorticity magnitude - SPEC-LIT §56.2.
///
/// **Not** [`strain_rate_mag`], and the difference is not a factor: in a pure
/// shear the two agree, and in an irrotational strain this is zero while `S`
/// is not. Spalart-Allmaras's production term (SPEC-LIT (56.3)) takes this
/// one, and taking `S` there is a silent error a log-layer test cannot catch.
pub fn vorticity_mag(
    gpu: &Gpu,
    kern: &TurbKernels,
    out: &mut DevBuf<Scalar>,
    grad_u: &DevBuf<Tensor>,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    // The PAR-09 room (SPEC-LIT 139.6): the per-cell buffers of the SST
    // blend allocate at `n_local` on a part, and the kernels thread the `n`
    // owned cells only, so the room is admitted and never read. A whole
    // mesh has `n_local == n_cells` and passes what it always passed.
    if out.len() < n {
        expect_len(out, n, "out")?;
    }
    if grad_u.len() < n {
        expect_len(grad_u, n, "grad_u")?;
    }

    let nl = n as Label;
    let f = kern.vorticity.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(out)
            .arg(grad_u)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// `sqrt(sum_ij (dU_j/dx_i)²)`, the Frobenius norm of the FULL velocity
/// gradient - SPEC-LIT §56.2, and the denominator of SPEC-LIT (57.7)'s `r_d`,
/// `r_dt` and `r_dl`.
///
/// A third invariant, distinct from both [`strain_rate_mag`] and
/// [`vorticity_mag`], satisfying `F² = (S² + Omega²)/2` identically. It is
/// computed from the nine components rather than from that identity so the
/// identity remains something `tests` can check.
pub fn grad_frobenius(
    gpu: &Gpu,
    kern: &TurbKernels,
    out: &mut DevBuf<Scalar>,
    grad_u: &DevBuf<Tensor>,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    // The PAR-09 room (SPEC-LIT 139.6): the per-cell buffers of the SST
    // blend allocate at `n_local` on a part, and the kernels thread the `n`
    // owned cells only, so the room is admitted and never read. A whole
    // mesh has `n_local == n_cells` and passes what it always passed.
    if out.len() < n {
        expect_len(out, n, "out")?;
    }
    if grad_u.len() < n {
        expect_len(grad_u, n, "grad_u")?;
    }

    let nl = n as Label;
    let f = kern.grad_frobenius.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(out)
            .arg(grad_u)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

// ==========================================================================
//  RasCore
// ==========================================================================

/// Everything two turbulence models have in common: the kernels, the matrix,
/// the linear-solver workspace, the wall-function tables, `nu_t`, and the
/// scratch each transport equation needs.
///
/// Allocated once. Nothing in an outer iteration allocates, both because a
/// time loop should not and because a CUDA graph cannot capture an
/// allocation at all.
/// **SPEC-LIT §86.3.** What turns `ddt(psi) + div(phi, psi)` into
/// `ddt(rho, psi) + div(phi_m, psi)` on the ONE assembly
/// [`RasCore::assemble_transport`] and its siblings share.
///
/// The `phi` carried in the [`FlowState`] handed alongside this is the MASS
/// flux `phi_m = rho_f phi`, so every convective line of that assembly - the
/// scheme weights, `fvm_div_gauss`, the bounded correction, the deferred
/// correction - is on the mass flux with no branch at all. What this struct
/// supplies is the three things that are NOT a flux: the density time levels
/// the `ddt` carries, the face density the laplacian is weighted by, and
/// (86.4)'s continuity coefficient.
pub struct MassWeighting<'a> {
    /// `rho^n`, `[n_cells]`.
    pub rho: &'a DevBuf<Scalar>,
    /// `rho^{n-1}`, `[n_cells]`.
    pub rho0: &'a DevBuf<Scalar>,
    /// `rho^{n-2}`, `[n_cells]`.
    pub rho00: &'a DevBuf<Scalar>,

    /// `rho_f` on every face, `[n_if]`/`[n_bf]`. The diffusivity
    /// `Gamma_eff |Sf|` is multiplied by it, which turns
    /// `laplacian(D_eff, Y)` into `laplacian(rho D_eff, Y)`.
    pub rho_face: &'a GpuSurfaceScalarField,

    /// `[n_cells]` `a_N rho + a_0 rho^0 + a_00 rho^00` -
    /// [`crate::timescheme::Ddt::rho_continuity`], the ddt half of the
    /// discrete continuity residual. Read ONLY when the case asked for
    /// `bounded`; see (86.4).
    pub cont_ddt: &'a DevBuf<Scalar>,
}

pub struct RasCore<'m> {
    pub mesh: &'m GpuMesh,
    pub ctrl: TurbulenceControls,
    pub wall: WallFunctionCoeffs,

    pub fv: FvKernels,
    pub fld: FieldKernels,
    pub ldu: LduKernels,
    pub sol: SolverKernels,
    pub turb: TurbKernels,

    /// The `ddt` term of every equation this core assembles - SPEC-LIT 13.
    pub ddt: Ddt,

    /// Which cells the wall functions own.
    pub wd: WallData,
    pub a: GpuLduMatrix,
    pub ws: SolverWorkspace,

    /// The eddy viscosity, which is the model's output and the momentum
    /// equation's input.
    pub nut: GpuScalarField,

    /// `[n_cells]` `grad U`, component `(i,j) = dU_j/dx_i`.
    pub grad_u: DevBuf<Tensor>,
    /// `[n_cells]` the production term `G`.
    pub g: DevBuf<Scalar>,
    /// `[n_cells]` `∇·u`, zero for a discretely conservative flux.
    pub div_u: DevBuf<Scalar>,

    /// Buoyancy production, when the case has gravity and a temperature -
    /// SPEC-LIT §17. `None` leaves every equation exactly as it was, which is
    /// what an isothermal or zero-gravity run wants.
    pub buoyancy: Option<BuoyancyProduction>,
    /// `[n_cells]` `G_b`, and the `C_3` that goes with it.
    pub gb: DevBuf<Scalar>,
    pub c3: DevBuf<Scalar>,
    /// `[n_cells]` `grad(T)`, rebuilt from the temperature each outer
    /// iteration.
    grad_t: DevBuf<Vec3>,

    /// `[n_if]` / `[n_bf]` `Gamma_eff·|Sf|`.
    gamma: DevBuf<Scalar>,
    b_gamma: DevBuf<Scalar>,
    /// `[n_if]` / `[n_bf]` convection weights.
    wts: DevBuf<Scalar>,
    b_wts: DevBuf<Scalar>,
    /// `[n_cells]` gradient of the transported scalar - the limited schemes
    /// and the non-orthogonal correction both need it.
    grad_psi: DevBuf<Vec3>,

    /// `[n_cells]` linearised source coefficients, filled by the model's own
    /// source kernel and handed straight to [`crate::fv::fvm_su`],
    /// [`crate::fv::fvm_sp`] and [`crate::fv::fvm_susp`].
    ///
    /// Public because they are the one part of the shared machinery a model
    /// writes rather than reads, and hiding them behind three setters would
    /// only move the same three lines.
    pub su: DevBuf<Scalar>,
    pub sp: DevBuf<Scalar>,
    pub susp: DevBuf<Scalar>,

    /// `[n_cells]` `k` as it was at the top of the last `correct`, and the
    /// scratch the change is formed in.
    k_prev: DevBuf<Scalar>,
    diff: DevBuf<Scalar>,
    /// Two one-element landing pads for the convergence reduction.
    red_a: DevBuf<Scalar>,
    red_b: DevBuf<Scalar>,

    // The decomposed seams - SPEC-LIT 139.6 (PAR-12). Both `Option`s are
    // `None` for every serial run, where each new arm is the call this core
    // has always made; a decomposed model is handed its
    // [`FlowExchange`](crate::distflow::FlowExchange) and
    // [`ComponentRoute`](crate::momentum::ComponentRoute) through
    // [`Self::set_exchange`] / [`Self::set_route`].
    /// The rank's field exchange, when the model runs on a part.
    exchange: Option<Box<dyn crate::distflow::FlowExchange + 'm>>,
    /// The part's SPMD Krylov route for every equation this core solves.
    route: Option<Box<dyn crate::momentum::ComponentRoute + 'm>>,
    /// `[n_proc_faces]` the part's processor boundary faces, ascending - the
    /// faces whose diffusivity is interpolated as an internal face's is.
    proc_faces: Option<DevBuf<Label>>,
    /// `proc_faces`' length, kept because the time loop must not allocate and
    /// the launcher needs a count.
    n_proc_faces: usize,
    /// `[n_local]` the diffusivity multiplier with its halo filled by the
    /// exchange, rebuilt from the model's owned `r_sigma` each blended
    /// assembly.
    r_sigma_halo: Option<DevBuf<Scalar>>,

    /// `[n_cells]` the `M psi^{n-1}` scratch of
    /// [`Ddt::add_theta_weighted`] (SPEC-LIT 13.1, T20-TS-01). `Some` only
    /// when the gated scheme is `CrankNicolson`, so every other scheme
    /// allocates exactly what it did and SPEC-LIT §81's "no per-iteration
    /// allocation" holds.
    theta_scratch: Option<DevBuf<Scalar>>,

    /// SPEC-LIT 13.3 (T20-TS-02): has [`Self::open_time_step`] opened a
    /// step since construction or the last [`Self::restart_time_steps`]?
    /// The next opening advances the ddt counter exactly when this is set,
    /// so the counter reads `k` during the k-th opened step (k = 0, 1, ...).
    step_opened: bool,
}

/// SPEC-LIT 13.3 (T20-PLM-01): what one `correct_pass` does with the time step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepPass {
    /// Open the next time step, then solve: the old levels rotate and the ddt
    /// counter opens through `RasCore::open_time_step` - what every `correct`
    /// has always done.
    Opens,
    /// A further outer pass of the step the last `Opens` pass opened: no level
    /// moves and the counter does not advance; the equation is re-assembled
    /// from the latest iterate against the step's own old levels.
    Continues,
}

/// SPEC-LIT 13.3 (T20-PLM-01): R-P1 for the entry `who`, as `Error::Config` -
/// a `Continues` pass with no step opened since construction or `initialise`.
pub(crate) fn continues_without_an_open_step(who: &str) -> Error {
    Error::Config(format!(
        "{who}: a StepPass::Continues pass re-solves the time step the last \
         StepPass::Opens pass opened, and no step has been opened since \
         construction or initialise (SPEC-LIT 13.3). Alternative: make the \
         step's first pass StepPass::Opens."
    ))
}

impl<'m> RasCore<'m> {
    pub fn new(
        gpu: &Gpu,
        hm: &HostMesh,
        mesh: &'m GpuMesh,
        ctrl: TurbulenceControls,
        wall: WallFunctionCoeffs,
        wall_faces: &crate::field_setup::WallFaces,
        roughness: &crate::field_setup::NutRoughness,
    ) -> Result<Self> {
        if hm.n_cells != mesh.n_cells || hm.n_boundary_faces != mesh.n_boundary_faces {
            return Err(Error::Config(format!(
                "RasCore::new: the host mesh has ({}, {}) cells/boundary faces \
                 and the device mesh ({}, {})",
                hm.n_cells, hm.n_boundary_faces, mesh.n_cells, mesh.n_boundary_faces
            )));
        }

        // A degenerate mesh still gets one-element buffers: a zero-length
        // device allocation is an error, and every launcher returns early on
        // `n == 0` so nothing reads them.
        //
        // The PAR-09 room (SPEC-LIT 139.6, PAR-12): the per-cell buffers of
        // the equation assembly are `n_local` long, because the `fvc_`/`fvm_`
        // calls they feed expect the room on a part; the kernels thread
        // owned cells only, so the room is admitted and never read. A whole
        // mesh has `n_local == n_cells`, so a serial run allocates and
        // launches exactly what it always did.
        let nc = mesh.n_local().max(1);
        let nif = mesh.n_internal_faces.max(1);
        let nbf = mesh.n_boundary_faces.max(1);

        // The time scheme `ddtSchemes` named, in full. This used to be a
        // single `1/dt` that was zero when steady, which turned
        // `backward` and `localEuler` into first-order Euler in silence
        // (SPEC-LIT 13.3, 13.4).
        // `relaxed = k_relax < 1.0`: this is also the ddt a passive
        // scalar built on `RasCore` (`scalar_transport::Transport`) gets,
        // so `CrankNicolson` becomes reachable there too whenever the
        // case leaves that equation's relaxation factor at 1 (SPEC-LIT
        // §13.1, `timescheme::Ddt::new_with_relax`).
        let ddt = Ddt::new_with_relax(
            gpu,
            mesh,
            ctrl.ddt.reconciled(ctrl.steady),
            ctrl.delta_t,
            ctrl.lts,
            ctrl.k_relax < 1.0,
        )?;
        // SPEC-LIT 13.1 (T20-TS-01): the `M psi^{n-1}` scratch exists for the
        // gated `CrankNicolson` only.
        let theta_scratch = if matches!(ddt.scheme, DdtScheme::CrankNicolson(_)) {
            Some(gpu.zeros(mesh.n_cells.max(1))?)
        } else {
            None
        };

        Ok(Self {
            mesh,
            ctrl,
            wall,

            fv: FvKernels::new(gpu)?,
            fld: FieldKernels::new(gpu)?,
            ldu: LduKernels::new(gpu)?,
            sol: SolverKernels::new(gpu)?,
            turb: TurbKernels::new(gpu)?,

            ddt,

            // SPEC-LIT §29.1/§29.2: `roughness` is `nut`'s own per-face
            // `Ks`/`Cs` (or [`crate::field_setup::NutRoughness::none`] where
            // the caller has none - a passive scalar's `RasCore`, or a case
            // with no `nut` file) - see `WallData::build`'s own doc for why
            // this is read from `nut` alone, never derived from another
            // field (SPEC-LIT §15.5).
            wd: WallData::build(gpu, hm, wall_faces, roughness)?,
            a: GpuLduMatrix::new(gpu, mesh)?,
            ws: SolverWorkspace::for_mesh(gpu, mesh)?,

            nut: GpuScalarField::zeros(gpu, mesh, "nut")?,

            grad_u: gpu.zeros(nc)?,
            g: gpu.zeros(nc)?,
            div_u: gpu.zeros(nc)?,

            buoyancy: None,
            gb: gpu.zeros(nc)?,
            c3: gpu.zeros(nc)?,
            grad_t: gpu.zeros(nc)?,

            gamma: gpu.zeros(nif)?,
            b_gamma: gpu.zeros(nbf)?,
            wts: gpu.zeros(nif)?,
            b_wts: gpu.zeros(nbf)?,
            grad_psi: gpu.zeros(nc)?,

            su: gpu.zeros(nc)?,
            sp: gpu.zeros(nc)?,
            susp: gpu.zeros(nc)?,

            k_prev: gpu.zeros(nc)?,
            diff: gpu.zeros(nc)?,
            red_a: gpu.zeros(1)?,
            red_b: gpu.zeros(1)?,

            exchange: None,
            route: None,
            proc_faces: None,
            n_proc_faces: 0,
            r_sigma_halo: None,
            theta_scratch,
            step_opened: false,
        })
    }

    /// SPEC-LIT 13.3, 105.16 (T20-TS-02): open one time step of the ddt
    /// counter. Closes the step the previous opening took (`advance(dt)`)
    /// when there was one, then records that a step is open; the first
    /// opening after construction or [`Self::restart_time_steps`] therefore
    /// leaves the counter at 0, and `backward` takes its Euler row. Host-only:
    /// it launches nothing, and rotates no field level (the caller does).
    pub fn open_time_step(&mut self, dt: Scalar) {
        if self.step_opened {
            self.ddt.advance(dt);
        }
        self.step_opened = true;
    }

    /// SPEC-LIT 20.6: the deltaT of the next step to open. The first opening
    /// does not advance the counter, so before it the counter takes the step
    /// itself. Euler alone: its row reads this deltaT and nothing older.
    /// Host-only.
    pub fn set_delta_t(&mut self, dt: Scalar) -> Result<()> {
        if self.ddt.scheme != DdtScheme::Euler {
            return Err(Error::Config(format!(
                "RasCore::set_delta_t: ddt {:?}; a turbulence model changes its step under Euler alone (SPEC-LIT 20.6)",
                self.ddt.scheme
            )));
        }
        if !(dt.is_finite() && dt > 0.0) {
            return Err(Error::Config(format!("RasCore::set_delta_t: deltaT = {dt}; it has to be finite and positive")));
        }
        self.ctrl.delta_t = dt;
        if !self.step_opened {
            self.ddt.state.dt = dt;
        }
        Ok(())
    }

    /// SPEC-LIT 105.17 (T20-TS-02): the next [`Self::open_time_step`] is a
    /// first step again - the counter returns to 0 at the current `dt` and
    /// no step counts as opened. Host-only.
    pub fn restart_time_steps(&mut self) {
        self.ddt.state = crate::timescheme::TimeState::new(self.ddt.state.dt);
        self.step_opened = false;
    }

    /// SPEC-LIT 13.3 (T20-PLM-01): has a step been opened since construction
    /// or the last [`Self::restart_time_steps`]? Reads `step_opened`.
    /// Host-only.
    pub fn step_is_open(&self) -> bool {
        self.step_opened
    }

    /// `nu_t = 0` everywhere, boundary faces included, and the Robin triple
    /// rewritten so nothing can put a value back.
    ///
    /// What `simulationType laminar;` and `RAS { turbulence off; }` mean.
    /// Both used to be read and discarded, so the model ran regardless and the
    /// momentum equation saw an eddy viscosity the case had switched off. The
    /// boundary triple is set to `fr = 1, refValue = 0` rather than left
    /// alone, because a zero-gradient `nut` face would otherwise pick the
    /// internal value back up the next time boundary conditions are
    /// evaluated - and on a wall-function patch `turbNutBoundary` would do it
    /// unasked.
    pub fn freeze_nut(&mut self, gpu: &Gpu) -> Result<()> {
        let zeros_c = vec![0.0 as Scalar; self.nut.f.len()];
        let zeros_b = vec![0.0 as Scalar; self.nut.bf.len()];
        let ones_b = vec![1.0 as Scalar; self.nut.fr.len()];

        gpu.write(&mut self.nut.f, &zeros_c)?;
        gpu.write(&mut self.nut.f0, &zeros_c)?;
        gpu.write(&mut self.nut.bf, &zeros_b)?;
        gpu.write(&mut self.nut.fr, &ones_b)?;
        gpu.write(&mut self.nut.ref_value, &zeros_b)?;
        gpu.write(&mut self.nut.ref_grad, &zeros_b)?;
        Ok(())
    }

    /// The eddy-viscosity ceiling of SPEC-LIT §6.1's *DESIGN* note:
    /// `nut_max = nutMaxCoeff · nu`.
    ///
    /// Expressed as a multiple of the molecular viscosity rather than as an
    /// absolute number because that is the only form that means the same
    /// thing in air and in water.
    #[inline]
    pub fn nut_max(&self, nu: Scalar) -> Scalar {
        self.ctrl.nut_max_coeff * nu
    }

    /// `grad U`, `G` and `∇·u` - the three fields both models' sources are
    /// built from.
    ///
    /// `G` uses the `nu_t` of the *previous* outer iteration, which is the
    /// standard segregated lag: the production a cell sees is the one implied
    /// by the eddy viscosity the momentum equation was solved with.
    ///
    /// Under [`TurbulenceControls::ignore_dilatation`] (SPEC-LIT 20.6) the
    /// first is made deviatoric and the last stays the zero it was built as.
    pub fn update_flow_derived(&mut self, gpu: &Gpu, flow: &FlowState) -> Result<()> {
        let n = self.mesh.n_cells;

        crate::fv::fvc_grad_vector(gpu, &self.fv, &mut self.grad_u, flow.u, self.mesh)?;
        if self.ctrl.ignore_dilatation {
            deviatoric(gpu, &self.turb, &mut self.grad_u, n)?;
        }
        crate::fv::turbulence_production(gpu, &self.fv, &mut self.g, &self.nut.f, &self.grad_u, n)?;
        if !self.ctrl.ignore_dilatation {
            fvc_div_surface(gpu, &self.fv, &mut self.div_u, flow.phi, self.mesh)?;
        }

        Ok(())
    }

    /// Assemble `ddt(psi) + div(phi, psi) - laplacian((nu + r_sigma·nu_t), psi)`
    /// into [`Self::a`], which is zeroed first.
    ///
    /// The source terms are the caller's to add afterwards; they are the only
    /// thing that distinguishes one turbulence equation from another.
    ///
    /// `r_sigma` is `1/sigma` rather than `sigma` because that is what the
    /// diffusivity expression multiplies by, and because passing the
    /// reciprocal makes `sigma = 0` - a meaningless setting - impossible to
    /// express rather than a division by zero on the device.
    ///
    /// `conv` is THIS equation's `divSchemes` entry. It is a parameter and not
    /// a field of the controls because `div(phi,k)` and `div(phi,epsilon)` are
    /// two dictionary entries and a case is entitled to differ between them -
    /// the reader this replaced took whichever it found first and used it for
    /// every equation in the run, momentum included.
    /// The controls this core was built with.
    pub fn controls(&self) -> &TurbulenceControls {
        &self.ctrl
    }

    /// `grad(T)`, then `G_b` and `C_3` - SPEC-LIT §17.
    ///
    /// A no-op when [`Self::buoyancy`] is `None` or gravity is zero, and in
    /// that case `gb` keeps whatever it held, which nothing then reads.
    ///
    /// `t` must have had its boundary conditions evaluated since its internal
    /// field last changed: the Green-Gauss gradient reads `t.bf` directly, and
    /// a stale boundary value near a hot inlet is exactly where the sign of
    /// this term is decided.
    pub fn update_buoyancy_production(
        &mut self,
        gpu: &Gpu,
        t: &GpuScalarField,
        u: &GpuVectorField,
    ) -> Result<bool> {
        // SPEC-LIT 139.6 (PAR-12): `G_b` reads `grad(T)`, and a decomposed
        // run has no T gradient across the cut - the gradient pass reads
        // `t.bf` and the neighbour cells' values at the far cell of every
        // face, none of which the exchange of PAR-12 moves. A driver that
        // attached buoyancy AFTER `set_exchange` is refused here, the same
        // rule `set_exchange` states for one attached before. Without a
        // buoyancy attached the call is the serial no-op it always was.
        if self.exchange.is_some() && self.buoyancy.is_some() {
            return Err(Error::Config(
                "distflow: a decomposed RasCore cannot build the buoyancy \
                 production G_b - it reads grad(T) at the far cell of a face, \
                 and the temperature's gradient has no halo on the turbulence \
                 path yet (PAR-12); run the model serial, or decompose an \
                 isothermal case"
                    .to_string(),
            ));
        }
        let Some(b) = self.buoyancy else {
            return Ok(false);
        };
        if !b.is_active() {
            return Ok(false);
        }
        let n = self.mesh.n_cells;
        if n == 0 {
            return Ok(false);
        }

        crate::fv::fvc_grad_scalar(gpu, &self.fv, &mut self.grad_t, t, self.mesh)?;

        let Self { turb, gb, c3, nut, grad_t, .. } = self;
        buoyancy_production(gpu, turb, gb, c3, &nut.f, grad_t, &t.f, &u.f, &b, n)?;
        Ok(true)
    }

    pub fn assemble_transport(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
        psi: &GpuScalarField,
        conv: DivEntry,
        r_sigma: Scalar,
    ) -> Result<()> {
        self.a.zero(gpu)?;

        face_diffusivity(
            gpu,
            &self.turb,
            &mut self.gamma,
            &mut self.b_gamma,
            &self.nut,
            self.mesh,
            flow.nu,
            r_sigma,
        )?;

        self.assemble_after_diffusivity(gpu, flow, psi, conv, None)
    }

    /// [`Self::assemble_transport`] for a MASS-WEIGHTED equation -
    /// `SPEC-LIT` §86.3:
    ///
    /// ```text
    /// ddt(rho, psi) + div(phi_m, psi) - laplacian(rho Gamma_eff, psi) = 0
    /// ```
    ///
    /// `flow.phi` must already BE the mass flux `phi_m = rho_f phi`; this
    /// function does not build it, because the whole point of §86.2 is that
    /// the flux is one object shared with the equation that already convects
    /// with it rather than a second one assembled here.
    ///
    /// Everything downstream of the diffusivity is literally the same code
    /// [`Self::assemble_transport`] reaches - the same scheme weights, the
    /// same `fvm_div_gauss`, the same deferred correction - because it is the
    /// same equation with a different flux in it. The two differences are
    /// named in `assemble_after_diffusivity` and are the only places `mass`
    /// is read.
    pub fn assemble_transport_mass_weighted(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
        psi: &GpuScalarField,
        conv: DivEntry,
        r_sigma: Scalar,
        mass: &MassWeighting<'_>,
    ) -> Result<()> {
        self.a.zero(gpu)?;

        face_diffusivity(
            gpu,
            &self.turb,
            &mut self.gamma,
            &mut self.b_gamma,
            &self.nut,
            self.mesh,
            flow.nu,
            r_sigma,
        )?;

        // `Gamma_eff |Sf|` -> `rho_f Gamma_eff |Sf|`. The laminar half is
        // then `rho D` and the turbulent half `rho nu_t/Sc_t = mu_t/Sc_t`,
        // which is what a mass fraction in `rho Y` diffuses with.
        crate::field_ops::multiply_field(
            gpu,
            &self.fld,
            &mut self.gamma,
            &mass.rho_face.f,
            self.mesh.n_internal_faces,
        )?;
        crate::field_ops::multiply_field(
            gpu,
            &self.fld,
            &mut self.b_gamma,
            &mass.rho_face.bf,
            self.mesh.n_boundary_faces,
        )?;

        self.assemble_after_diffusivity(gpu, flow, psi, conv, Some(mass))
    }

    /// [`Self::assemble_transport_mass_weighted`] with the laminar half of
    /// the diffusivity read per cell and boundary face from `lam` (m2/s)
    /// instead of `flow.nu` - SPEC-LIT §133.17. The only difference is
    /// [`crate::mixdiff::gamma_lam`] in place of [`face_diffusivity`]; the
    /// `rho_f` products and `assemble_after_diffusivity` are the same calls.
    #[allow(clippy::too_many_arguments)]
    pub fn assemble_transport_mass_weighted_lam(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
        psi: &GpuScalarField,
        conv: DivEntry,
        r_sigma: Scalar,
        mass: &MassWeighting<'_>,
        lam: &GpuScalarField,
        k: &crate::mixdiff::MixDiffKernels,
    ) -> Result<()> {
        self.a.zero(gpu)?;

        crate::mixdiff::gamma_lam(
            gpu,
            k,
            &mut self.gamma,
            &mut self.b_gamma,
            &self.nut,
            lam,
            self.mesh,
            r_sigma,
        )?;

        crate::field_ops::multiply_field(
            gpu,
            &self.fld,
            &mut self.gamma,
            &mass.rho_face.f,
            self.mesh.n_internal_faces,
        )?;
        crate::field_ops::multiply_field(
            gpu,
            &self.fld,
            &mut self.b_gamma,
            &mass.rho_face.bf,
            self.mesh.n_boundary_faces,
        )?;

        self.assemble_after_diffusivity(gpu, flow, psi, conv, Some(mass))
    }

    /// [`Self::assemble_transport`] with the diffusivity `a·nu + b·nu_t` -
    /// SPEC-LIT §41.2.
    ///
    /// `assemble_transport(r_sigma)` is `assemble_transport_affine(1, r_sigma)`
    /// bit for bit (see [`face_diffusivity_affine`]), so §40 reaches the same
    /// arithmetic through this entry point as §6.1 does through the other, and
    /// §41 reaches `alpha (nu + nu_t)` - which the other cannot express at all.
    pub fn assemble_transport_affine(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
        psi: &GpuScalarField,
        conv: DivEntry,
        a: Scalar,
        b: Scalar,
    ) -> Result<()> {
        self.a.zero(gpu)?;

        face_diffusivity_affine(
            gpu,
            &self.turb,
            &mut self.gamma,
            &mut self.b_gamma,
            &self.nut,
            self.mesh,
            flow.nu,
            a,
            b,
        )?;

        self.assemble_after_diffusivity(gpu, flow, psi, conv, None)
    }

    /// [`Self::assemble_transport`] with `sigma` read per cell rather than
    /// passed as a constant - SPEC-LIT §6.3.
    ///
    /// SST's diffusivity multiplier is `F1·sigma_1 + (1 - F1)·sigma_2`, which
    /// is a field. Everything downstream of the diffusivity - the convection
    /// scheme, the time scheme, the bounded correction, the deferred
    /// correction, the laplacian and its non-orthogonal correction - is
    /// literally the same code, because it is the same equation; only the
    /// number multiplying `nu_t` on a face differs.
    pub fn assemble_transport_blended(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
        psi: &GpuScalarField,
        conv: DivEntry,
        r_sigma: &DevBuf<Scalar>,
    ) -> Result<()> {
        self.a.zero(gpu)?;

        // SPEC-LIT 139.6 (PAR-12): the blend multiplier crosses the halo
        // first. The owned values are copied into the `n_local` room and the
        // exchange fills its halo - on EVERY rank with an exchange, because
        // the exchange is collective - and both passes read the room: the
        // internal-face pass its owned cells, the coupled pass below the
        // processor faces' halo cells. Serially `exchange` and
        // `r_sigma_halo` are `None` and `r_sigma` itself is the pass buffer -
        // nothing here moves.
        let Self { fld, exchange, r_sigma_halo, .. } = self;
        let pass: &DevBuf<Scalar> = match (exchange.as_mut(), r_sigma_halo.as_mut()) {
            (Some(x), Some(halo)) => {
                crate::field_ops::copy_field(gpu, fld, halo, r_sigma, self.mesh.n_cells)?;
                x.cells(gpu, halo)?;
                &*halo
            }
            _ => r_sigma,
        };

        face_diffusivity_cell(
            gpu,
            &self.turb,
            &mut self.gamma,
            &mut self.b_gamma,
            &self.nut,
            pass,
            self.mesh,
            flow.nu,
        )?;

        // On a part the processor faces' diffusivity is an internal face's,
        // not the owner-only value the boundary pass just wrote; the coupled
        // kernel overwrites exactly those faces from the same exchanged
        // room. Nothing here moves for a serial run: `proc_faces` is `None`
        // and this block is a failed `if`.
        if self.n_proc_faces > 0 {
            let Self { r_sigma_halo, proc_faces, turb, b_gamma, nut, mesh, .. } = self;
            let halo = r_sigma_halo
                .as_mut()
                .expect("proc_faces is set only with a halo buffer");
            let faces = proc_faces
                .as_ref()
                .expect("n_proc_faces > 0 implies proc_faces");
            face_diffusivity_coupled_cell(
                gpu,
                turb,
                b_gamma,
                nut,
                halo,
                faces,
                self.n_proc_faces,
                *mesh,
                flow.nu,
            )?;
        }

        self.assemble_after_diffusivity(gpu, flow, psi, conv, None)
    }

    /// [`Self::assemble_transport_blended`] for a MASS-WEIGHTED equation -
    /// SPEC-LIT §156.1 (DST-05), the rho-weighted SST:
    ///
    /// ```text
    /// ddt(rho, psi) + div(phi_m, psi) - laplacian(rho_f (nu + sigma nu_t), psi) = 0
    /// ```
    ///
    /// with `sigma` read per cell, as SST's blend needs. The same contract as
    /// [`Self::assemble_transport_mass_weighted`]: `flow.phi` must already BE
    /// the mass flux, and everything after the diffusivity is the one
    /// assembly every entry point shares. At `rho == 1` this is
    /// [`Self::assemble_transport_blended`] bit for bit: the face
    /// diffusivity is multiplied by an exact `1`, and the `ddt` is the first
    /// term written into the zeroed matrix, so `fma(sv*a_N, 1, 0)` and
    /// `fma(sv, a_N, 0)` are the same rounding of the same product.
    pub fn assemble_transport_blended_mass_weighted(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
        psi: &GpuScalarField,
        conv: DivEntry,
        r_sigma: &DevBuf<Scalar>,
        mass: &MassWeighting<'_>,
    ) -> Result<()> {
        self.a.zero(gpu)?;

        face_diffusivity_cell(
            gpu,
            &self.turb,
            &mut self.gamma,
            &mut self.b_gamma,
            &self.nut,
            r_sigma,
            self.mesh,
            flow.nu,
        )?;

        crate::field_ops::multiply_field(
            gpu,
            &self.fld,
            &mut self.gamma,
            &mass.rho_face.f,
            self.mesh.n_internal_faces,
        )?;
        crate::field_ops::multiply_field(
            gpu,
            &self.fld,
            &mut self.b_gamma,
            &mass.rho_face.bf,
            self.mesh.n_boundary_faces,
        )?;

        self.assemble_after_diffusivity(gpu, flow, psi, conv, Some(mass))
    }

    /// [`Self::assemble_transport`] with the face diffusivity supplied by
    /// the CALLER - SPEC-LIT §56.6.
    ///
    /// The three entry points above all build `Gamma_eff` from `nu_t`.
    /// Spalart-Allmaras's is `(nu + nu~ f_n)/sigma`, built from the
    /// TRANSPORTED field, which none of them can express. Rather than adding
    /// a fourth `face_diffusivity_*` here - the coefficient belongs to that
    /// model, not to this shared core - the caller fills the two face buffers
    /// through `fill` and everything downstream is literally the same code,
    /// because it is the same equation.
    ///
    /// `fill` is handed `(gamma, b_gamma, mesh)`: `[n_internal_faces]` and
    /// `[n_boundary_faces]` of `Gamma_eff·|Sf|`, the product
    /// [`crate::fv::fvm_laplacian`] takes.
    pub fn assemble_transport_with_face_diffusivity<F>(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
        psi: &GpuScalarField,
        conv: DivEntry,
        fill: F,
    ) -> Result<()>
    where
        F: FnOnce(&mut DevBuf<Scalar>, &mut DevBuf<Scalar>, &GpuMesh) -> Result<()>,
    {
        self.a.zero(gpu)?;
        fill(&mut self.gamma, &mut self.b_gamma, self.mesh)?;
        self.assemble_after_diffusivity(gpu, flow, psi, conv, None)
    }

    /// Everything an eddy-viscosity transport equation does once its face
    /// diffusivity exists. Split out so the constant-`sigma` and blended-
    /// `sigma` entry points cannot drift apart: there is one assembly, and the
    /// only thing the two callers choose is how `Gamma_eff` was formed.
    fn assemble_after_diffusivity(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
        psi: &GpuScalarField,
        conv: DivEntry,
        // SPEC-LIT §86.3. `None` is every line of this function as it stood
        // before §86, and is what all four constant-density entry points
        // above pass: the `match` and the `if let` below are the WHOLE
        // difference, which is what makes the constant-density path bitwise
        // identical by construction rather than by comparison (§86.6).
        mass: Option<&MassWeighting<'_>>,
    ) -> Result<()> {
        let scheme: crate::fv::DivScheme = conv.scheme.into();

        // A limited scheme reads the upwind cell's gradient to form
        // `r = 2(d·grad psi_U)/(psi_N - psi_P) - 1`, and a deferred-correction
        // scheme (SPEC-LIT §11.1) needs the same gradient for its explicit
        // half, so it has to exist before the weights do.
        if scheme.needs_gradient() {
            fvc_grad_scalar_scheme(
                gpu,
                &self.fv,
                &mut self.grad_psi,
                psi,
                self.mesh,
                self.ctrl.grad_scheme,
            )?;
        }

        div_scheme_weights(
            gpu,
            &self.fv,
            Some(&mut self.wts),
            Some(&mut self.b_wts),
            scheme,
            flow.phi,
            psi,
            if scheme.needs_gradient() {
                Some(&self.grad_psi)
            } else {
                None
            },
            self.mesh,
        )?;

        // `localEuler` needs the local step rebuilt from the flux this
        // iteration produced (SPEC-LIT 13.2); every other scheme ignores this.
        self.ddt.update_local_step(gpu, flow.phi, self.mesh)?;

        // SPEC-LIT 13: whichever scheme `ddtSchemes` named. Both old levels
        // are passed even for Euler, which ignores the second - a caller that
        // has only one cannot ask for `backward` and be quietly given Euler.
        match mass {
            // SPEC-LIT 13.1 (T20-TS-01): a `CrankNicolson` equation's ddt is
            // deferred to the solve, which applies theta to the finished
            // spatial matrix and only then adds the Euler-row ddt
            // ([`Ddt::add_theta_weighted`]); adding it here would put V/dt on
            // the diagonal before theta scaled it.
            None if matches!(self.ddt.scheme, DdtScheme::CrankNicolson(_)) => {}
            None => self.ddt.add(gpu, &mut self.a, self.mesh, &psi.f0, &psi.f00, 1.0)?,
            // SPEC-LIT §86.3: `ddt(rho, psi)`, each old level carrying its
            // OWN density, which is what makes the discrete term conserve
            // `rho psi` rather than `psi`.
            Some(mw) => self.ddt.add_rho(
                gpu,
                &mut self.a,
                self.mesh,
                mw.rho,
                mw.rho0,
                mw.rho00,
                &psi.f0,
                &psi.f00,
                1.0,
            )?,
        }

        fvm_div_gauss(
            gpu,
            &self.fv,
            &mut self.a,
            self.mesh,
            flow.phi,
            &self.wts,
            &self.b_wts,
            psi,
            1.0,
        )?;

        // `bounded Gauss ...`: subtract the spurious source a non-solenoidal
        // flux injects (SPEC-LIT §3.1). Costs one pass and is identically zero
        // when phi conserves mass.
        if conv.bounded {
            fvm_div_bounded_correction(gpu, &self.fv, &mut self.a, self.mesh, flow.phi, 1.0)?;

            // SPEC-LIT (86.4): on a mass-weighted equation the discrete
            // continuity residual has TWO halves, and the line above is only
            // the flux one. Subtracting `psi_P` times the other half as well
            // is what makes `bounded` preserve a uniform field EXACTLY - with
            // `psi = 1` the whole row is then `R_P - R_P = 0` - which is the
            // property `bounded` exists for and which it does NOT have on a
            // variable-density equation without this term. It is also
            // precisely §86.4's second half, "the d(rho)/dt half of the
            // difference above, which `bounded` does not touch".
            if let Some(mw) = mass {
                crate::fv::fvm_sp(gpu, &self.fv, &mut self.a, self.mesh, mw.cont_ddt, -1.0)?;
            }
        }

        // The explicit half of `linearUpwind`/`cubic` (SPEC-LIT §11.1). The
        // gradient is the one the weights pass just built.
        if scheme.correction().is_some() {
            fvm_div_correction(
                gpu,
                &self.fv,
                &mut self.a,
                self.mesh,
                flow.phi,
                &self.grad_psi,
                scheme,
                1.0,
            )?;
        }

        fvm_laplacian(
            gpu,
            &self.fv,
            &mut self.a,
            self.mesh,
            &self.gamma,
            &self.b_gamma,
            psi,
            -1.0,
        )?;

        if self.ctrl.sn_grad.applies() {
            fvc_grad_scalar_scheme(
                gpu,
                &self.fv,
                &mut self.grad_psi,
                psi,
                self.mesh,
                self.ctrl.grad_scheme,
            )?;
            fvm_laplacian_non_orth_correction(
                gpu,
                &self.fv,
                &mut self.a,
                self.mesh,
                &self.gamma,
                &self.b_gamma,
                psi,
                &self.grad_psi,
                self.ctrl.sn_grad,
                -1.0,
            )?;
        }

        Ok(())
    }

    /// Under-relax, apply the wall constraint if the equation has one, fold
    /// the boundary coefficients in, solve, and refresh the boundary values.
    ///
    /// The order is not free. [`relax`] must see the *unfolded* diagonal, so
    /// it comes before [`add_boundary_contributions`]; the wall constraint
    /// must come after the relaxation that would otherwise re-open the row it
    /// closes, and before the fold that would add coefficients back into it.
    pub fn solve_equation(
        &mut self,
        gpu: &Gpu,
        psi: &mut GpuScalarField,
        alpha: Scalar,
        sc: &SolverControls,
        constrain_walls: bool,
    ) -> Result<SolverPerformance> {
        self.solve_equation_with(gpu, psi, alpha, sc, constrain_walls, false)
    }

    /// [`Self::solve_equation`] with the fixed-value constraint of SPEC-LIT
    /// §18 as well.
    ///
    /// `constrain_fixed` runs [`crate::ldu_ops::set_values`] on the flags a
    /// [`crate::sources::SourceSet`] wrote. It happens AFTER the boundary fold
    /// and after relaxation, which is the only order that means anything: a
    /// row eliminated before the fold would have the boundary coefficients
    /// added straight back into it, and a row eliminated before relaxation
    /// would then have its pinned diagonal divided by alpha.
    ///
    /// **`CrankNicolson`** (SPEC-LIT 13.1, T20-TS-01): the assembly left this
    /// equation's ddt out, and it is added here, after the relaxation, the
    /// wall constraint and the fold, by [`Ddt::add_theta_weighted`]; every row
    /// a constraint pins is then pinned again. A relaxation factor other than
    /// 1 and a decomposed solve are refused by name before any launch.
    pub fn solve_equation_with(
        &mut self,
        gpu: &Gpu,
        psi: &mut GpuScalarField,
        alpha: Scalar,
        sc: &SolverControls,
        constrain_walls: bool,
        constrain_fixed: bool,
    ) -> Result<SolverPerformance> {
        self.refuse_crank_nicolson_solve(alpha, self.route.is_some())?;
        relax(gpu, &self.ldu, &mut self.a, self.mesh, &psi.f, alpha)?;

        if constrain_walls {
            if let Some(x) = &mut self.exchange {
                // SPEC-LIT 139.6 (PAR-12): `constrain_wall_cells` split across
                // the cut. The mark half first, then the two constraint
                // arrays across the halo - `lduSetValues` reads `isFixed` at a
                // coupled face's NEIGHBOUR cell, which on a part is a halo
                // cell that only the exchange can fill - then the same fold,
                // in the same position (after the relaxation that would
                // re-open the row, before the boundary fold).
                mark_wall_cells(gpu, &mut self.a, self.mesh, &self.wd)?;
                x.cells_label(gpu, &mut self.a.is_fixed)?;
                x.cells(gpu, &mut self.a.fixed_value)?;
                crate::ldu_ops::set_values(gpu, &self.ldu, &mut self.a, self.mesh)?;
            } else {
                constrain_wall_cells(gpu, &self.ldu, &mut self.a, self.mesh, &self.wd)?;
            }
        }

        add_boundary_contributions(gpu, &self.ldu, &mut self.a, self.mesh)?;

        self.add_theta_ddt(gpu, psi, constrain_walls)?;

        if constrain_fixed {
            crate::ldu_ops::set_values(gpu, &self.ldu, &mut self.a, self.mesh)?;
        }

        // `solvers/<var>/solver` is honoured rather than discarded: PCG when
        // the case asked for it and the matrix is symmetric, PBiCGStab
        // otherwise, and an error where the two cannot be reconciled
        // (SPEC-LIT 8.2, 13.4). A transport equation carrying convection is
        // asymmetric, so `solver PCG;` on one is now refused instead of
        // running BiCGStab and saying nothing.
        // SPEC-LIT 139.6 (PAR-12): on a part the final solve goes through the
        // SPMD Krylov (every residual norm the world's), exactly as
        // `solve_equation_route` does; `None` - every serial run - is the
        // rank-local call above, launch for launch.
        match self.route.as_mut() {
            Some(r) => r.solve_component(gpu, &mut psi.f, &self.a, self.mesh, sc),
            None => {
                crate::solver::solve(gpu, &self.sol, &mut psi.f, &self.a, self.mesh, &mut self.ws, sc)
            }
        }
    }

    /// SPEC-LIT 139.5 (PAR-11): [`Self::solve_equation_with`], with the final
    /// solve through `route` when `Some`.
    ///
    /// `None` -> exactly `self.solve_equation_with(gpu, psi, alpha, sc,
    /// constrain_walls, constrain_fixed)`, launch for launch. `Some` runs the
    /// same relax / constrain_wall_cells / add_boundary_contributions /
    /// set_values steps and hands the assembled system to the part's SPMD
    /// Krylov instead of the rank-local one - the seam
    /// `ScalarTransport::set_route` (PAR-11) drives.
    pub fn solve_equation_route(
        &mut self,
        gpu: &Gpu,
        psi: &mut GpuScalarField,
        alpha: Scalar,
        sc: &SolverControls,
        constrain_walls: bool,
        constrain_fixed: bool,
        route: Option<&mut (dyn crate::momentum::ComponentRoute + '_)>,
    ) -> Result<SolverPerformance> {
        self.refuse_crank_nicolson_solve(alpha, route.is_some())?;
        relax(gpu, &self.ldu, &mut self.a, self.mesh, &psi.f, alpha)?;

        if constrain_walls {
            if let Some(x) = &mut self.exchange {
                // SPEC-LIT 139.6 (PAR-12): `constrain_wall_cells` split across
                // the cut. The mark half first, then the two constraint
                // arrays across the halo - `lduSetValues` reads `isFixed` at a
                // coupled face's NEIGHBOUR cell, which on a part is a halo
                // cell that only the exchange can fill - then the same fold,
                // in the same position (after the relaxation that would
                // re-open the row, before the boundary fold).
                mark_wall_cells(gpu, &mut self.a, self.mesh, &self.wd)?;
                x.cells_label(gpu, &mut self.a.is_fixed)?;
                x.cells(gpu, &mut self.a.fixed_value)?;
                crate::ldu_ops::set_values(gpu, &self.ldu, &mut self.a, self.mesh)?;
            } else {
                constrain_wall_cells(gpu, &self.ldu, &mut self.a, self.mesh, &self.wd)?;
            }
        }

        add_boundary_contributions(gpu, &self.ldu, &mut self.a, self.mesh)?;

        self.add_theta_ddt(gpu, psi, constrain_walls)?;

        if constrain_fixed {
            crate::ldu_ops::set_values(gpu, &self.ldu, &mut self.a, self.mesh)?;
        }

        match route {
            Some(r) => r.solve_component(gpu, &mut psi.f, &self.a, self.mesh, sc),
            None => {
                crate::solver::solve(gpu, &self.sol, &mut psi.f, &self.a, self.mesh, &mut self.ws, sc)
            }
        }
    }

    /// SPEC-LIT 13.1 (T20-TS-01): what a `CrankNicolson` solve refuses, by
    /// name, before it makes a single launch. Nothing under any other scheme.
    ///
    /// * a relaxation factor other than 1 - [`Ddt::new_with_relax`] gates on
    ///   `k_relax` only, and the models solve `epsilon`, `omega`, `nuTilda`,
    ///   `gamma` and `ReThetat` with factors of their own;
    /// * a decomposed solve (`exchange` or an SPMD route) - the explicit half
    ///   of theta reads `psi^{n-1}` at processor faces, whose halo is not
    ///   exchanged.
    fn refuse_crank_nicolson_solve(&self, alpha: Scalar, routed: bool) -> Result<()> {
        if !matches!(self.ddt.scheme, DdtScheme::CrankNicolson(_)) {
            return Ok(());
        }
        if alpha != 1.0 {
            return Err(Error::Config(format!(
                "ddtSchemes named `CrankNicolson` and this equation is solved \
                 with a relaxation factor of {alpha} (SPEC-LIT 13.1). The \
                 relaxation would sit in the slot the theta weighting needs, \
                 and the two cannot be combined. Alternative: a relaxation \
                 factor of 1 for this equation, or `backward`."
            )));
        }
        if self.exchange.is_some() || routed {
            return Err(Error::Config(
                "distflow: ddtSchemes named `CrankNicolson` on a decomposed \
                 equation - the explicit half of the theta weighting reads \
                 psi^{n-1} at processor faces, whose halo is not exchanged \
                 (SPEC-LIT 13.1). Alternative: `Euler` or `backward`."
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// SPEC-LIT 13.1 (T20-TS-01): the `CrankNicolson` ddt, after the boundary
    /// fold - [`Ddt::add_theta_weighted`] - and the wall rows pinned again,
    /// because theta and the ddt just changed every diagonal the wall
    /// constraint had set. The §18 fixed-value rows are re-pinned by the
    /// `set_values` the caller runs next. A no-op under every other scheme.
    fn add_theta_ddt(
        &mut self,
        gpu: &Gpu,
        psi: &GpuScalarField,
        constrain_walls: bool,
    ) -> Result<()> {
        if !matches!(self.ddt.scheme, DdtScheme::CrankNicolson(_)) {
            return Ok(());
        }
        let Some(scratch) = self.theta_scratch.as_mut() else {
            return Err(Error::Config(
                "ddtSchemes named `CrankNicolson` but the theta scratch was \
                 never built (SPEC-LIT 13.1); the scheme was set after \
                 RasCore::new"
                    .to_string(),
            ));
        };
        self.ddt.add_theta_weighted(
            gpu,
            &self.ldu,
            &mut self.a,
            self.mesh,
            &psi.f0,
            &psi.f00,
            scratch,
        )?;
        if constrain_walls {
            crate::ldu_ops::set_values(gpu, &self.ldu, &mut self.a, self.mesh)?;
        }
        Ok(())
    }

    /// `k_prev <- k`. Called at the top of every `correct`, so that
    /// [`Self::convergence_measure`] reports the change across whatever span
    /// of iterations the caller chose to check over.
    pub fn store_k_prev(&mut self, gpu: &Gpu, k: &DevBuf<Scalar>) -> Result<()> {
        crate::field_ops::copy_field(gpu, &self.fld, &mut self.k_prev, k, self.mesh.n_cells)
    }

    /// `max|k - k_prev| / max|k|`, the steady-state convergence measure.
    ///
    /// Relative to the largest `k` in the field rather than cell by cell:
    /// a per-cell ratio is dominated by the quietest corner of the domain,
    /// where `k` is at its floor and any change at all is enormous relative to
    /// it, and a run would then never be declared converged.
    ///
    /// **This is the only function in the module that touches the host.** Two
    /// eight-byte reads, once every `convergence_check_every` iterations, and
    /// never from inside a captured graph.
    pub fn convergence_measure(&mut self, gpu: &Gpu, k: &DevBuf<Scalar>) -> Result<Scalar> {
        let n = self.mesh.n_cells;
        if n == 0 {
            return Ok(0.0);
        }

        abs_diff(gpu, &self.turb, &mut self.diff, k, &self.k_prev, n)?;
        device_max_mag(gpu, &self.sol, &mut self.red_a, &self.diff, &mut self.ws.partials, n)?;
        device_max_mag(gpu, &self.sol, &mut self.red_b, k, &mut self.ws.partials, n)?;

        let change = gpu.download(&self.red_a)?;
        let scale = gpu.download(&self.red_b)?;

        let d = change.first().copied().unwrap_or(0.0);
        let s = scale.first().copied().unwrap_or(0.0);

        // SPEC-LIT 139.6 (PAR-12): the two maxima are RANK-local reductions;
        // on a part they are the WORLD's, or two ranks of one outer iteration
        // would disagree about whether the model converged. The same
        // NaN-propagating max the flow path reduces with.
        let (d, s) = if let Some(x) = &mut self.exchange {
            (x.max(d)?, x.max(s)?)
        } else {
            (d, s)
        };

        Ok(if s > 0.0 { d / s } else { d })
    }
}

// ==========================================================================
//  The decomposed seams - SPEC-LIT 139.6 (PAR-12)
// ==========================================================================

impl<'m> RasCore<'m> {
    /// Set the exchange a decomposed model runs through: the field halo +
    /// boundary evaluation of [`Self::correct_bc`], the raw-cell halos of the
    /// wall-cell constraint, the processor faces of the coupled diffusivity
    /// and the world's maxima of [`Self::convergence_measure`]. `None` (the
    /// default) leaves every serial call launch for launch.
    ///
    /// Refusals ([`Error::Config`], starting `distflow: `), checked only when
    /// `x` is `Some`, in this order:
    ///
    /// 1. `snGrad` not `uncorrected`, or a non-orthogonal corrector - both
    ///    read a cell gradient at the far cell of a face, and gradients have
    ///    no halo on the turbulence path yet;
    /// 2. `k`'s or `epsilon`'s (or `omega`'s) `divScheme` neither `upwind` nor
    ///    `central` (named with `{:?}`) - the other schemes read the far cell's
    ///    gradient too;
    /// 3. `gradSchemes` not plain `Gauss linear` - a limiter reads its
    ///    neighbours' extrema;
    /// 4. buoyancy production attached - `G_b` needs the temperature's
    ///    gradient, which PAR-12 does not exchange;
    /// 5. `ddtSchemes` naming `CrankNicolson` (SPEC-LIT 13.1, T20-TS-01) - the
    ///    explicit half of the theta weighting reads `psi^{n-1}` at processor
    ///    faces, whose halo is not exchanged.
    ///
    /// Then the processor faces: every boundary face of every patch whose
    /// `type_name` is `"processor"` (a TRUE cyclic patch is not one of them),
    /// ascending, uploaded once - and the `n_local` halo buffer the blended
    /// assembly fills, allocated on every rank with an exchange (its halo
    /// exchange is collective, processor faces or not).
    pub fn set_exchange(
        &mut self,
        gpu: &Gpu,
        hm: &HostMesh,
        x: Option<Box<dyn crate::distflow::FlowExchange + 'm>>,
    ) -> Result<()> {
        if let Some(_) = &x {
            if self.ctrl.sn_grad != crate::fv::SnGradScheme::Uncorrected
                || self.ctrl.n_non_orth_correctors > 0
            {
                return Err(Error::Config(format!(
                    "distflow: snGrad {:?} with {} non-orthogonal corrector(s) \
                     reads a cell gradient at the far cell of a face, and \
                     gradients have no halo on the turbulence path yet \
                     (PAR-12); a decomposed RAS model runs snGrad uncorrected \
                     and zero correctors only",
                    self.ctrl.sn_grad, self.ctrl.n_non_orth_correctors
                )));
            }
            for (what, conv) in [("k", self.ctrl.k_conv()), ("epsilon", self.ctrl.eps_conv())] {
                match conv.scheme {
                    crate::fv::DivScheme::Upwind | crate::fv::DivScheme::Central => {}
                    other => {
                        return Err(Error::Config(format!(
                            "distflow: {what} divScheme {other:?} needs a cell \
                             gradient at the far cell of a face, and gradients \
                             have no halo on the turbulence path yet (PAR-12); \
                             a decomposed RAS model runs upwind or central \
                             convection only"
                        )));
                    }
                }
            }
            if self.ctrl.grad_scheme != crate::fv::GradScheme::GAUSS {
                return Err(Error::Config(format!(
                    "distflow: gradSchemes {} limits or reconstructs from the \
                     neighbours' values, which cross the cut; a decomposed RAS \
                     model runs plain Gauss linear only (PAR-12)",
                    self.ctrl.grad_scheme.describe()
                )));
            }
            if self.buoyancy.is_some() {
                return Err(Error::Config(
                    "distflow: a decomposed RAS model cannot run the buoyancy \
                     production G_b - it reads grad(T) at the far cell of a \
                     face, and the temperature's gradient has no halo on the \
                     turbulence path yet (PAR-12)"
                        .to_string(),
                ));
            }
            if matches!(self.ddt.scheme, DdtScheme::CrankNicolson(_)) {
                return Err(Error::Config(
                    "distflow: ddtSchemes named `CrankNicolson` on a decomposed \
                     RAS model - the explicit half of the theta weighting reads \
                     psi^{n-1} at processor faces, whose halo is not exchanged \
                     (SPEC-LIT 13.1). Alternative: `Euler` or `backward`."
                        .to_string(),
                ));
            }
        }

        match x {
            Some(x) => {
                // The processor faces: kind Cyclic, `type_name` "processor" -
                // a TRUE cyclic patch carries its own name and is NOT one of
                // these (SPEC-LIT 139.1). Ascending by construction: the
                // patches are stored in order and each patch's faces ascend.
                let mut faces: Vec<Label> = Vec::new();
                for pi in &hm.patches {
                    if pi.type_name == "processor" {
                        faces.extend((pi.start..pi.start + pi.size).map(|b| b as Label));
                    }
                }
                if faces.is_empty() {
                    self.proc_faces = None;
                    self.n_proc_faces = 0;
                } else {
                    let mut buf = gpu.zeros(faces.len())?;
                    gpu.write(&mut buf, &faces)?;
                    self.proc_faces = Some(buf);
                    self.n_proc_faces = faces.len();
                }
                // The room is allocated on EVERY rank with an exchange, not
                // only on ranks with processor faces: the blend multiplier's
                // halo exchange is collective, and a part whose neighbours
                // reach it through a cut cyclic couple alone has a halo and
                // no processor face - skipping the exchange there would
                // leave its neighbours waiting.
                self.r_sigma_halo = Some(gpu.zeros(self.mesh.n_local().max(1))?);
                self.exchange = Some(x);
            }
            None => {
                self.exchange = None;
                self.proc_faces = None;
                self.n_proc_faces = 0;
                self.r_sigma_halo = None;
            }
        }
        Ok(())
    }

    /// SPEC-LIT 139.6 (PAR-12): set where every equation this core solves is
    /// solved - the part's SPMD Krylov behind
    /// [`ComponentRoute`](crate::momentum::ComponentRoute); `None` (the
    /// default) keeps the rank-local [`crate::solver::solve`], launch for
    /// launch.
    pub fn set_route(&mut self, route: Option<Box<dyn crate::momentum::ComponentRoute + 'm>>) {
        self.route = route;
    }

    /// True when a decomposed run's exchange is set.
    pub fn has_exchange(&self) -> bool {
        self.exchange.is_some()
    }

    /// A transported scalar's halo then boundary evaluation on a part; the
    /// plain `correct_boundary_conditions` a serial run has always made,
    /// launch for launch, when the exchange is `None`.
    pub fn correct_bc(&mut self, gpu: &Gpu, psi: &mut GpuScalarField) -> Result<()> {
        if let Some(x) = &mut self.exchange {
            x.field(gpu, &self.fld, psi, self.mesh)
        } else {
            crate::field_ops::correct_boundary_conditions(gpu, &self.fld, psi, self.mesh)
        }
    }

    /// [`Self::correct_bc`] for `nu_t`, whose boundary faces the model owns
    /// and whose halo the kernels read at a coupled face's far cell.
    pub fn correct_nut_bc(&mut self, gpu: &Gpu) -> Result<()> {
        if let Some(x) = &mut self.exchange {
            x.field(gpu, &self.fld, &mut self.nut, self.mesh)
        } else {
            crate::field_ops::correct_boundary_conditions(gpu, &self.fld, &mut self.nut, self.mesh)
        }
    }
}

// ==========================================================================
//  Tests
// ==========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::BcKind;

    fn gpu() -> Option<Gpu> {
        Gpu::new(0).ok()
    }

    /// `cuda/turbulence.cu` hard-codes these two numbers to decide which
    /// boundary faces the model owns. If the enum moves, `nu_t` silently
    /// stops being written on half the boundary.
    #[test]
    fn bc_kind_values_match_the_device() {
        assert_eq!(BcKind::Calculated as Label, 4);
        assert_eq!(BcKind::NutkWallFunction as Label, 20);
        // Every wall-function kind must sort at or above the threshold the
        // kernel tests against.
        for k in [
            BcKind::NutkWallFunction,
            BcKind::NutUWallFunction,
            BcKind::NutLowReWallFunction,
            BcKind::EpsilonWallFunction,
            BcKind::OmegaWallFunction,
            BcKind::KqRWallFunction,
            BcKind::KLowReWallFunction,
        ] {
            assert!(k as Label >= 20, "{k:?} sorts below the wall-function range");
        }
    }

    // ----------------------------------------------------------------------
    //  The blended diffusivity - SPEC-LIT §6.3
    // ----------------------------------------------------------------------

    /// [`face_diffusivity_cell`] must be [`face_diffusivity`] when `sigma`
    /// happens to be uniform, bit for bit.
    ///
    /// They are the same expression in the same multiplication order, and the
    /// only difference is where `rSigma` is read from - so anything but exact
    /// equality would mean one of the two had drifted. That matters because
    /// SST at `F_1 = 1` must reproduce k-omega exactly
    /// (`models::k_omega_sst::tests::forcing_f1_to_one_reproduces_k_omega`
    /// measures it to 1e-11 relative), and it cannot if the two diffusivity
    /// kernels disagree in the last bit.
    #[test]
    fn blended_diffusivity_matches_the_uniform_one() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let (mut hm, points, faces) =
            crate::mesh::topology::tests::box_mesh([4, 4, 1], Vec3::new(0.25, 0.3, 0.2));
        hm.compute_geometry(&points, &faces).expect("geometry");
        hm.build_cell_face_maps();
        let m = GpuMesh::upload(&gpu, &hm)?;

        let kern = TurbKernels::new(&gpu)?;
        let mut nut = GpuScalarField::zeros(&gpu, &m, "nut")?;

        // A varying nu_t, so the interpolation weights are actually exercised
        // rather than cancelling.
        let cells: Vec<Scalar> = (0..hm.n_cells)
            .map(|c| 1e-3 + 1e-4 * c as Scalar)
            .collect();
        let bfaces: Vec<Scalar> = (0..hm.n_boundary_faces)
            .map(|b| 2e-3 + 5e-5 * b as Scalar)
            .collect();
        gpu.write(&mut nut.f, &cells)?;
        gpu.write(&mut nut.bf, &bfaces)?;

        let nu: Scalar = 1.5e-5;
        let sigma: Scalar = 0.856;
        let uniform = gpu.upload(&vec![sigma; hm.n_cells])?;

        let nif = hm.n_internal_faces.max(1);
        let nbf = hm.n_boundary_faces.max(1);

        let mut a_i: DevBuf<Scalar> = gpu.zeros(nif)?;
        let mut a_b: DevBuf<Scalar> = gpu.zeros(nbf)?;
        let mut b_i: DevBuf<Scalar> = gpu.zeros(nif)?;
        let mut b_b: DevBuf<Scalar> = gpu.zeros(nbf)?;

        face_diffusivity(&gpu, &kern, &mut a_i, &mut a_b, &nut, &m, nu, sigma)?;
        face_diffusivity_cell(&gpu, &kern, &mut b_i, &mut b_b, &nut, &uniform, &m, nu)?;
        gpu.sync()?;

        let (ha_i, hb_i) = (gpu.download(&a_i)?, gpu.download(&b_i)?);
        let (ha_b, hb_b) = (gpu.download(&a_b)?, gpu.download(&b_b)?);

        for (f, (x, y)) in ha_i.iter().zip(&hb_i).enumerate() {
            assert_eq!(x, y, "internal face {f}: {x} against {y}");
        }
        for (f, (x, y)) in ha_b.iter().zip(&hb_b).enumerate() {
            assert_eq!(x, y, "boundary face {f}: {x} against {y}");
        }

        // And it must genuinely vary with sigma, or the comparison above is
        // between two constants.
        let doubled = gpu.upload(&vec![2.0 * sigma; hm.n_cells])?;
        face_diffusivity_cell(&gpu, &kern, &mut b_i, &mut b_b, &nut, &doubled, &m, nu)?;
        gpu.sync()?;
        let c_i = gpu.download(&b_i)?;
        assert!(
            c_i.iter().zip(&ha_i).any(|(x, y)| (x - y).abs() > 1e-12 * y.abs()),
            "doubling sigma changed no face diffusivity"
        );

        Ok(())
    }

    /// SPEC-LIT §41.2 and §41.6: `face_diffusivity_affine(1, r)` must be
    /// [`face_diffusivity`] **bit for bit**, or the one kernel §40 and §41
    /// both go through is not the kernel §6.1 has been validated with.
    ///
    /// `a·nu` with `a` an exact `1.0` is exact in IEEE-754, so this is a
    /// statement about the arithmetic ORDER as much as about the value - the
    /// two kernels form `w·gP + (1-w)·gN` in the same order and multiply by
    /// `|Sf|` at the same point, which is the part that would drift if one of
    /// them were rewritten.
    ///
    /// And the second half: `affine(alpha, alpha)` must NOT equal
    /// `face_diffusivity(alpha)`, because `alpha(nu + nu_t)` is not
    /// `nu + alpha nu_t`. That is the whole reason the kernel exists, and a
    /// test that only checked the reduction would pass on a kernel that
    /// ignored `a` entirely.
    #[test]
    // f32 (F32-17): face 25's identity gap is 1.1e-5 relative, past the cap
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn the_affine_diffusivity_reduces_to_the_plain_one_bitwise() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let (mut hm, points, faces) =
            crate::mesh::topology::tests::box_mesh([4, 4, 1], Vec3::new(0.25, 0.3, 0.2));
        hm.compute_geometry(&points, &faces).expect("geometry");
        hm.build_cell_face_maps();
        let m = GpuMesh::upload(&gpu, &hm)?;

        let kern = TurbKernels::new(&gpu)?;
        let mut nut = GpuScalarField::zeros(&gpu, &m, "nut")?;

        // Awkward magnitudes on purpose: a nu_t that is sometimes far above
        // and sometimes far below nu, so `a*nu` cannot be lost in the sum.
        let cells: Vec<Scalar> = (0..hm.n_cells)
            .map(|c| 1e-7 * (1.0 + 37.0 * c as Scalar).powi(3))
            .collect();
        let bfaces: Vec<Scalar> = (0..hm.n_boundary_faces)
            .map(|b| 2e-6 + 5e-5 * (b % 13) as Scalar)
            .collect();
        gpu.write(&mut nut.f, &cells)?;
        gpu.write(&mut nut.bf, &bfaces)?;

        let nu: Scalar = 1.5e-5;
        let nif = hm.n_internal_faces.max(1);
        let nbf = hm.n_boundary_faces.max(1);

        let mut a_i: DevBuf<Scalar> = gpu.zeros(nif)?;
        let mut a_b: DevBuf<Scalar> = gpu.zeros(nbf)?;
        let mut b_i: DevBuf<Scalar> = gpu.zeros(nif)?;
        let mut b_b: DevBuf<Scalar> = gpu.zeros(nbf)?;

        for r_sigma in [1.0 as Scalar, 1.0 / 1.2, 1.0 / 1.3, 1.39, 0.769_230_769_230_769_2] {
            face_diffusivity(&gpu, &kern, &mut a_i, &mut a_b, &nut, &m, nu, r_sigma)?;
            face_diffusivity_affine(&gpu, &kern, &mut b_i, &mut b_b, &nut, &m, nu, 1.0, r_sigma)?;
            gpu.sync()?;

            // The bit-identity asserted below is a claim about nvcc's FMA
            // CONTRACTION as much as about arithmetic, so the claim is first
            // shown to be non-vacuous: the two roundings of
            // `nu + r_sigma nu_t` - fused and unfused - must actually DIFFER
            // somewhere in this data, or a kernel that contracted differently
            // from the plain one would pass anyway.
            //
            // The boundary faces are the clean probe: `Gamma * |Sf|` with no
            // interpolation weight, so the rounding is visible undiluted.
            {
                let mut worst_ulp = 0i64;
                for (b, ntb) in bfaces.iter().enumerate() {
                    let sf = hm.b_mag_sf[b];
                    let unfused = (nu + r_sigma * ntb) * sf;
                    let fused = r_sigma.mul_add(*ntb, nu) * sf;
                    let d = (unfused.to_bits() as i64 - fused.to_bits() as i64).abs();
                    worst_ulp = worst_ulp.max(d);
                }
                if r_sigma == 1.0 {
                    assert_eq!(
                        worst_ulp, 0,
                        "at r_sigma = 1 the product is exact, so the two roundings \
                         must agree - if they do not, the probe is wrong"
                    );
                } else {
                    assert!(
                        worst_ulp > 0,
                        "r_sigma {r_sigma}: the fused and unfused roundings agree on \
                         every face, so the bit-identity below would pass on a kernel \
                         that contracted the wrong way. Pick harder numbers."
                    );
                }
                println!(
                    "r_sigma {r_sigma}: the fused and unfused roundings of \
                     nu + r_sigma nu_t differ by up to {worst_ulp} ULP on this data; \
                     the two KERNELS must still agree exactly"
                );
            }

            let (ha_i, hb_i) = (gpu.download(&a_i)?, gpu.download(&b_i)?);
            let (ha_b, hb_b) = (gpu.download(&a_b)?, gpu.download(&b_b)?);
            for (f, (x, y)) in ha_i.iter().zip(&hb_i).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "r_sigma {r_sigma}, internal face {f}: {x} against {y}"
                );
            }
            for (f, (x, y)) in ha_b.iter().zip(&hb_b).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "r_sigma {r_sigma}, boundary face {f}: {x} against {y}"
                );
            }
        }

        // alpha(nu + nu_t) is NOT nu + alpha nu_t, and the difference is
        // exactly (alpha - 1) nu on every face - which is what makes this a
        // measurement of the molecular part rather than of nothing.
        let alpha: Scalar = 1.39;
        face_diffusivity(&gpu, &kern, &mut a_i, &mut a_b, &nut, &m, nu, alpha)?;
        face_diffusivity_affine(&gpu, &kern, &mut b_i, &mut b_b, &nut, &m, nu, alpha, alpha)?;
        gpu.sync()?;
        let (ha_b, hb_b) = (gpu.download(&a_b)?, gpu.download(&b_b)?);
        let want = (alpha - 1.0) * nu;
        for (f, (x, y)) in ha_b.iter().zip(&hb_b).enumerate() {
            // The boundary face is the clean one: Gamma·|Sf| with no
            // interpolation, so the difference divides out exactly.
            let sf = hm.b_mag_sf[f];
            if sf <= 0.0 {
                continue;
            }
            let d = (y - x) / sf;
            assert!(
                (d - want).abs() <= 1e-12 * want,
                "boundary face {f}: affine - plain = {d}, expected (alpha-1)nu = {want}"
            );
        }

        Ok(())
    }

    // ----------------------------------------------------------------------
    //  The production term - SPEC-LIT §6
    // ----------------------------------------------------------------------

    /// SPEC-LIT §6 gives `G/nu_t` two ways and says the second is "the form to
    /// implement, because it avoids building the deviatoric tensor". They are
    /// only interchangeable if they are equal, including for a field with a
    /// non-zero divergence, where the `(2/3)tr²` term is what does the work.
    #[test]
    fn the_reduced_production_equals_the_long_form() {
        let cases = [
            // Solenoidal simple shear.
            Tensor { xx: 0.0, xy: 0.0, xz: 0.0,
                     yx: 3.0, yy: 0.0, yz: 0.0,
                     zx: 0.0, zy: 0.0, zz: 0.0 },
            // Solenoidal, fully three-dimensional.
            Tensor { xx: 1.0, xy: -2.0, xz: 0.5,
                     yx: 0.7, yy: 0.5, yz: -1.3,
                     zx: 2.1, zy: 0.2, zz: -1.5 },
            // Compressible: tr(grad U) = 2.4, so dev() is not the identity.
            Tensor { xx: 1.1, xy: -0.4, xz: 0.9,
                     yx: 0.3, yy: 0.8, yz: 1.7,
                     zx: -2.2, zy: 0.6, zz: 0.5 },
            Tensor::ZERO,
        ];

        for (i, g) in cases.iter().enumerate() {
            // The definition, spelled out: dev(twoSymm(grad U)) : grad U.
            let long = g.two_symm().dev().ddot(*g);
            let reduced = g.g_by_nut();

            let scale = long.abs().max(1.0);
            assert!(
                (reduced - long).abs() <= 1e-13 * scale,
                "case {i}: reduced {reduced}, long {long}"
            );
        }
    }

    /// A uniform strain field whose production is known in closed form.
    ///
    /// For `U = (A y, 0, 0)` the only non-zero gradient component is
    /// `dU_x/dy`, which by SPEC-LIT §1's convention is `(grad U)_{yx} = A`.
    /// Then `symm(grad U)` has `S_xy = S_yx = A/2`, the trace is zero, and
    ///
    /// ```text
    /// G/nu_t = 2 S:S = 2·(2·(A/2)²) = A²
    /// ```
    ///
    /// For the axisymmetric extension `U = (A x, A y, -2 A z)` the trace is
    /// again zero, `S = diag(A, A, -2A)`, and `G/nu_t = 2 S:S = 12 A²`.
    #[test]
    fn a_uniform_strain_gives_the_analytic_production() {
        let a: Scalar = 2.5;

        let shear = Tensor { xx: 0.0, xy: 0.0, xz: 0.0,
                             yx: a,   yy: 0.0, yz: 0.0,
                             zx: 0.0, zy: 0.0, zz: 0.0 };
        assert!((shear.g_by_nut() - a * a).abs() < 1e-13);

        let extension = Tensor { xx: a,   xy: 0.0, xz: 0.0,
                                 yx: 0.0, yy: a,   yz: 0.0,
                                 zx: 0.0, zy: 0.0, zz: -2.0 * a };
        assert!((extension.g_by_nut() - 12.0 * a * a).abs() < 1e-12);

        // Pure rotation does no work on the mean flow and must produce
        // nothing: grad U antisymmetric => twoSymm(grad U) = 0.
        let rotation = Tensor { xx: 0.0, xy: a,   xz: 0.0,
                                yx: -a,  yy: 0.0, yz: 0.0,
                                zx: 0.0, zy: 0.0, zz: 0.0 };
        assert!(rotation.g_by_nut().abs() < 1e-13);
    }

    /// The same three tensors through `fvProduction` on the device. The host
    /// expression is the specification; if the kernel disagrees, every source
    /// term built from `G` is wrong by the same amount.
    #[test]
    fn the_device_production_matches_the_host() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let a: Scalar = 2.5;
        let cases = vec![
            Tensor { xx: 0.0, xy: 0.0, xz: 0.0,
                     yx: a,   yy: 0.0, yz: 0.0,
                     zx: 0.0, zy: 0.0, zz: 0.0 },
            Tensor { xx: a,   xy: 0.0, xz: 0.0,
                     yx: 0.0, yy: a,   yz: 0.0,
                     zx: 0.0, zy: 0.0, zz: -2.0 * a },
            Tensor { xx: 1.1, xy: -0.4, xz: 0.9,
                     yx: 0.3, yy: 0.8,  yz: 1.7,
                     zx: -2.2, zy: 0.6, zz: 0.5 },
        ];
        let n = cases.len();

        let nut_host: Vec<Scalar> = (0..n).map(|i| 0.5 + i as Scalar).collect();

        let fv = FvKernels::new(&gpu)?;
        let grad = gpu.upload(&cases)?;
        let nut = gpu.upload(&nut_host)?;
        let mut out = gpu.zeros::<Scalar>(n)?;

        crate::fv::turbulence_production(&gpu, &fv, &mut out, &nut, &grad, n)?;
        gpu.sync()?;

        let got = gpu.download(&out)?;

        for i in 0..n {
            let want = nut_host[i] * cases[i].g_by_nut();
            assert!(
                (got[i] - want).abs() <= 1e-12 * want.abs().max(1.0),
                "cell {i}: device {} host {want}",
                got[i]
            );
        }

        // And the analytic values, so this is not just self-consistency.
        assert!((got[0] - nut_host[0] * a * a).abs() < 1e-12);
        assert!((got[1] - nut_host[1] * 12.0 * a * a).abs() < 1e-11);

        Ok(())
    }

    /// `turbStrainRateMag` must reproduce [`Tensor::strain_rate_mag_sqr`]'s
    /// square root - the two are used interchangeably by anything that limits
    /// `nu_t` on the strain rate.
    #[test]
    fn the_device_strain_rate_matches_the_host() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let cases = vec![
            Tensor { xx: 0.0, xy: 0.0, xz: 0.0,
                     yx: 3.0, yy: 0.0, yz: 0.0,
                     zx: 0.0, zy: 0.0, zz: 0.0 },
            Tensor { xx: 1.1, xy: -0.4, xz: 0.9,
                     yx: 0.3, yy: 0.8,  yz: 1.7,
                     zx: -2.2, zy: 0.6, zz: 0.5 },
        ];
        let n = cases.len();

        let kern = TurbKernels::new(&gpu)?;
        let grad = gpu.upload(&cases)?;
        let mut out = gpu.zeros::<Scalar>(n)?;

        strain_rate_mag(&gpu, &kern, &mut out, &grad, n)?;
        gpu.sync()?;

        let got = gpu.download(&out)?;
        for i in 0..n {
            let want = cases[i].strain_rate_mag_sqr().sqrt();
            assert!(
                (got[i] - want).abs() <= 1e-12 * want.max(1.0),
                "cell {i}: device {} host {want}",
                got[i]
            );
        }

        // Simple shear of magnitude A: S_xy = A/2, so sqrt(2 S:S) = A.
        assert!((got[0] - 3.0).abs() < 1e-12);

        Ok(())
    }

    // ----------------------------------------------------------------------
    //  The Boussinesq production - SPEC-LIT §121.6
    // ----------------------------------------------------------------------

    use crate::momentum::BuoyancyForm;

    /// The build's `Scalar` widened to the f64 the answer keys are computed
    /// in: a no-op in this build, the exact widening under `single`.
    #[allow(clippy::useless_conversion)]
    fn w64(x: Scalar) -> f64 {
        x as f64
    }

    /// The 8-ulp-of-the-build rule the §121.6 tests are written against.
    fn within_8_ulp(got: Scalar, want: f64) -> bool {
        let eps = Scalar::EPSILON as f64;
        (w64(got) - want).abs() <= 8.0 * eps * w64(got).abs()
    }

    /// Fixture F - six awkward cells for the §121.6 term: a `nut` spanning
    /// two decades, a `grad(T)` that turns the dot with `g` through both
    /// signs, `T` from 256 K to 1173.15 K (256 and 512 are the dyadic T the
    /// bitwise `beta = 1/T` checks hang off) and a velocity field that
    /// exercises the Henkes split.
    fn fixture_f() -> (Vec3, Scalar, Vec<Scalar>, Vec<Vec3>, Vec<Scalar>, Vec<Vec3>) {
        (
            Vec3::new(0.3, -0.2, -9.81),
            0.85,
            vec![0.02, 0.035, 0.011, 0.5, 0.0042, 1.3],
            vec![
                Vec3::new(0.0, 0.0, 50.0),
                Vec3::new(0.0, 0.0, -50.0),
                Vec3::new(2.0, -1.0, 30.0),
                Vec3::new(-1.0, 0.5, -80.0),
                Vec3::new(0.1, 0.2, 5.0),
                Vec3::new(-3.0, 2.0, -12.0),
            ],
            vec![256.0, 512.0, 293.15, 1173.15, 300.0, 350.5],
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 2.0),
                Vec3::new(0.3, -0.4, 1.2),
                Vec3::new(0.0, 0.7, 0.0),
                Vec3::new(-2.0, 1.0, -0.5),
            ],
        )
    }

    /// Launch [`buoyancy_production`] on plain buffers - the term needs no
    /// mesh - and read both results back.
    fn run_buoy(
        gpu: &Gpu,
        kern: &TurbKernels,
        nut: &[Scalar],
        grad_t: &[Vec3],
        t: &[Scalar],
        u: &[Vec3],
        b: &BuoyancyProduction,
    ) -> Result<(Vec<Scalar>, Vec<Scalar>)> {
        let n = nut.len();
        let nut_b = gpu.upload(nut)?;
        let grad_b = gpu.upload(grad_t)?;
        let t_b = gpu.upload(t)?;
        let u_b = gpu.upload(u)?;
        let mut gb: DevBuf<Scalar> = gpu.zeros(n)?;
        let mut c3: DevBuf<Scalar> = gpu.zeros(n)?;
        buoyancy_production(gpu, kern, &mut gb, &mut c3, &nut_b, &grad_b, &t_b, &u_b, b, n)?;
        gpu.sync()?;
        Ok((gpu.download(&gb)?, gpu.download(&c3)?))
    }

    /// SPEC-LIT §121.6 and (121.7): the Boussinesq `G_b` is the density-ratio
    /// `G_b` times exactly `beta*T`, whatever `C_3` convention runs beside
    /// it - and with `beta = 1/T` the two forms agree bit for bit, both
    /// kernels then scaling the same product by a dyadic.
    #[test]
    fn boussinesq_gb_equals_ratio_gb_times_t_beta() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };
        let kern = TurbKernels::new(&gpu)?;
        let (g, prt, nut, grad_t, t, u) = fixture_f();
        let beta: Scalar = 3.4e-3;

        for c3 in [C3Mode::Henkes, C3Mode::Constant(0.7)] {
            let ratio = BuoyancyProduction {
                g,
                prt,
                c3,
                form: BuoyancyForm::DensityRatio,
                ..Default::default()
            };
            let bous = BuoyancyProduction {
                g,
                prt,
                c3,
                form: BuoyancyForm::Boussinesq { beta },
                ..Default::default()
            };
            let (gb_r, c3_r) = run_buoy(&gpu, &kern, &nut, &grad_t, &t, &u, &ratio)?;
            let (gb_b, c3_b) = run_buoy(&gpu, &kern, &nut, &grad_t, &t, &u, &bous)?;

            for c in 0..nut.len() {
                assert_eq!(
                    c3_b[c].to_bits(),
                    c3_r[c].to_bits(),
                    "cell {c}: C_3 moved between the forms"
                );
                // (121.7): G_b,B = G_b,R * T * beta, cell by cell.
                let want = w64(gb_r[c]) * w64(t[c]) * w64(beta);
                assert!(
                    within_8_ulp(gb_b[c], want),
                    "cell {c}: device {} against (121.7) {want}",
                    gb_b[c]
                );
            }

            // beta = 1/T: both forms are then the same product scaled by a
            // dyadic, so the agreement is exact, bit for bit.
            for (cell, one_over_t) in [(0usize, 1.0 / 256.0), (1usize, 1.0 / 512.0)] {
                let exact = BuoyancyProduction {
                    g,
                    prt,
                    c3,
                    form: BuoyancyForm::Boussinesq { beta: one_over_t },
                    ..Default::default()
                };
                let (gb_e, _) = run_buoy(&gpu, &kern, &nut, &grad_t, &t, &u, &exact)?;
                assert_eq!(
                    gb_e[cell].to_bits(),
                    gb_r[cell].to_bits(),
                    "cell {cell}: beta = 1/T must give the ratio form bit for bit"
                );
            }
        }
        Ok(())
    }

    /// SPEC-LIT §121.6 carrying §17's sign argument over unchanged: `grad(T)`
    /// up against `g` down is a stable layer and `G_b < 0`; above a heat
    /// source the dot turns round and `G_b > 0`. Cell 0 is about
    /// -0.02308235.
    #[test]
    fn boussinesq_gb_sign_follows_the_stratification() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };
        let kern = TurbKernels::new(&gpu)?;
        let g = Vec3::new(0.0, 0.0, -9.81);
        let prt: Scalar = 0.85;
        let beta: Scalar = 2.0e-3;
        let nut = vec![0.02, 0.02];
        let grad_t = vec![Vec3::new(0.0, 0.0, 50.0), Vec3::new(0.0, 0.0, -50.0)];
        let t = vec![300.0, 300.0];
        let u = vec![Vec3::ZERO; 2];
        let b = BuoyancyProduction {
            g,
            prt,
            c3: C3Mode::Constant(0.0),
            form: BuoyancyForm::Boussinesq { beta },
            ..Default::default()
        };
        let (gb, _) = run_buoy(&gpu, &kern, &nut, &grad_t, &t, &u, &b)?;

        // The host formula in f64, with `rPrt` formed in `Scalar` first -
        // the kernel forms its rPrt the same way, and the answer key has to
        // round where the kernel rounds.
        let r_prt = 1.0 / prt;
        let dtdz = [50.0, -50.0];
        for c in 0..2 {
            let want = w64(beta) * w64(nut[c]) * w64(r_prt) * w64(g.z) * w64(dtdz[c]);
            assert!(
                within_8_ulp(gb[c], want),
                "cell {c}: device {} against (121.6) {want}",
                gb[c]
            );
        }
        assert!(gb[0] < 0.0, "a stable layer must destroy k, gave {}", gb[0]);
        assert!(gb[1] > 0.0, "above a heat source G_b must make k, gave {}", gb[1]);
        assert!(
            (w64(gb[0]) + 0.02308235).abs() < 1e-6,
            "cell 0 is about -0.02308235, gave {}",
            gb[0]
        );
        Ok(())
    }

    /// SPEC-LIT §121.6: the Boussinesq kernel reads no temperature, so a NaN
    /// or zero `t` cannot reach `G_b` - three launches identical but for the
    /// `t` buffer, and every bit of `G_b` must agree across them.
    #[test]
    fn boussinesq_gb_does_not_read_the_temperature() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };
        let kern = TurbKernels::new(&gpu)?;
        let (g, prt, nut, grad_t, t, u) = fixture_f();
        let b = BuoyancyProduction {
            g,
            prt,
            c3: C3Mode::Henkes,
            form: BuoyancyForm::Boussinesq { beta: 3.4e-3 },
            ..Default::default()
        };

        let (gb_finite, _) = run_buoy(&gpu, &kern, &nut, &grad_t, &t, &u, &b)?;
        let nans = vec![Scalar::NAN; nut.len()];
        let (gb_nan, _) = run_buoy(&gpu, &kern, &nut, &grad_t, &nans, &u, &b)?;
        let zeros = vec![0.0; nut.len()];
        let (gb_zero, _) = run_buoy(&gpu, &kern, &nut, &grad_t, &zeros, &u, &b)?;

        for c in 0..nut.len() {
            assert_eq!(
                gb_nan[c].to_bits(),
                gb_finite[c].to_bits(),
                "cell {c}: a NaN temperature leaked into G_b"
            );
            assert_eq!(
                gb_zero[c].to_bits(),
                gb_finite[c].to_bits(),
                "cell {c}: a zero temperature leaked into G_b"
            );
            assert!(
                gb_finite[c].is_finite(),
                "cell {}: {} is not finite",
                c,
                gb_finite[c]
            );
        }
        Ok(())
    }

    /// SPEC-LIT §121.6: a non-finite `beta` is refused BY NAME, as
    /// `Momentum::new` refuses it for the force. Host-side - no launch, so
    /// no card needed.
    #[test]
    fn boussinesq_production_refuses_a_non_finite_beta() {
        let mut b = BuoyancyProduction::default();
        assert_eq!(b.form, BuoyancyForm::DensityRatio);
        assert!(b.validate().is_ok());

        b.form = BuoyancyForm::Boussinesq { beta: 3.4e-3 };
        assert!(b.validate().is_ok());

        for beta in [Scalar::NAN, Scalar::INFINITY] {
            b.form = BuoyancyForm::Boussinesq { beta };
            let err = b
                .validate()
                .err()
                .expect("a non-finite beta must be refused");
            assert!(
                err.to_string().contains("beta"),
                "the refusal must name beta: {err}"
            );
        }
    }
}
