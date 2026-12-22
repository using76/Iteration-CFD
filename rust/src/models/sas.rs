// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! The scale-adaptive source of SST-SAS (`kOmegaSSTSAS`) - SPEC-LIT §164.
//!
//! Written from:
//!   Menter & Egorov, "The scale-adaptive simulation method for unsteady
//!     turbulent flow predictions. Part 1: Theory and model description",
//!     *Flow Turbul. Combust.* 85 (2010) 113-138,
//!     doi:10.1007/s10494-010-9264-5
//!   Egorov, Menter, Lechner & Cokljat, Part 2, *ibid.* 139-165; Egorov &
//!     Menter in *Advances in Hybrid RANS-LES Modelling*, NNFM 97, Springer
//!     (2008)
//!   ofgpu `SPEC-LIT.md` §164, which states every expression here, §6.3 for
//!     the SST model it is added to, and §33.1 for the second derivative
//! No GPL-licensed source was consulted.
//!
//! **The three papers are cited, not read** (paywalled). The form of `Q_SAS`
//! and the constants 3.51, 2/3, 2 and 0.11 are the T20-TRB-05 contract's
//! transcription (its decision D2), not digits checked on a page of the
//! paper. There is no `F_SAS` factor: the transcribed form has none, and a
//! case that writes `FSAS` is refused by name (§164.3).
//!
//! ```text
//! Q_SAS = max(T1 - T2, 0)
//! T1    = zeta2 kappa S^2 (L/L_vK)^2
//! T2    = C (2 k/sigma_Phi) max(|grad omega|^2/omega^2, |grad k|^2/k^2)
//! L     = sqrt(k)/(c_mu^(1/4) omega),   c_mu = beta*
//! L_vK  = max(kappa S/|U''|, C_s sqrt(kappa zeta2/(beta/c_mu - gamma)) Delta)
//! |U''| = |laplacian(U)|,   Delta = V^(1/3)
//! ```
//!
//! `Q_SAS` is added to SST's omega equation, per unit density; `beta` and
//! `gamma` are SST's own F1-blended fields and `kappa` is the wall
//! functions' (§15.6). [`SasSource`] is an OPTIONAL attachment of
//! [`crate::models::KOmegaSst`], as §57's length scale is: with none
//! attached the SST correction is the launches it always was.
//!
//! The kernels are `cuda/sas.cu`. [`twin`] is the host f64 mirror the tests
//! hold them against.

use cudarc::driver::{CudaFunction, PushKernelArg};

use crate::device::{cfg_for, DevBuf, Gpu, KernelSet};
use crate::error::{Error, Result};
use crate::field_ops::{set_field, FieldKernels};
use crate::mesh::{GpuMesh, HostMesh};
use crate::models::k_omega_sst::KOmegaSstCoeffs;
use crate::{Label, Scalar, Tensor, Vec3};

/// The four constants of SPEC-LIT §164.1, by their dictionary names.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SasCoeffs {
    /// `zeta2`: the first term's coefficient.
    pub zeta2: Scalar,
    /// `sigmaPhi`.
    pub sigma_phi: Scalar,
    /// `C`: the second term's coefficient.
    pub c: Scalar,
    /// `Cs`: the high-wave-number limiter's coefficient.
    pub cs: Scalar,
}

impl Default for SasCoeffs {
    fn default() -> Self {
        Self { zeta2: 3.51, sigma_phi: 2.0 / 3.0, c: 2.0, cs: 0.11 }
    }
}

impl SasCoeffs {
    /// Refuse, by name, a value the source cannot be evaluated with. The
    /// blended `beta/beta* - gamma` is linear in F1, so positive at both sets
    /// means positive in every cell. `zeta2 = 0` is legal: the first term is
    /// then identically zero and so is `Q_SAS`.
    pub fn check(&self, sst: &KOmegaSstCoeffs) -> Result<()> {
        let refuse = |key: &str, v: Scalar, reason: &str| {
            Err(Error::Config(format!(
                "kOmegaSSTSASCoeffs: {key} = {v} {reason} (SPEC-LIT 164.3)"
            )))
        };
        for (key, v) in [
            ("zeta2", self.zeta2),
            ("sigmaPhi", self.sigma_phi),
            ("C", self.c),
            ("Cs", self.cs),
        ] {
            if !v.is_finite() {
                return refuse(key, v, "is not a finite number");
            }
        }
        for (key, v) in [("zeta2", self.zeta2), ("C", self.c), ("Cs", self.cs)] {
            if v < 0.0 {
                return refuse(key, v, "must not be negative");
            }
        }
        if self.sigma_phi <= 0.0 {
            return refuse("sigmaPhi", self.sigma_phi, "divides k and must be positive");
        }
        for (key, beta, gamma) in [
            ("beta1/betaStar - gamma1", sst.beta_1, sst.gamma_1),
            ("beta2/betaStar - gamma2", sst.beta_2, sst.gamma_2),
        ] {
            let den = beta / sst.beta_star - gamma;
            if !(den > 0.0 && den.is_finite()) {
                return refuse(
                    key,
                    den,
                    "must be positive: L_vK's lower limit is Cs sqrt(kappa zeta2/(beta/betaStar - gamma)) Delta",
                );
            }
        }
        Ok(())
    }
}

// ==========================================================================
//  Kernels
// ==========================================================================

/// Every entry point in `cuda/sas.cu`, resolved once.
pub struct SasKernels {
    div_grad_u: CudaFunction,
    source: CudaFunction,
}

impl SasKernels {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        let k = KernelSet::new(gpu, crate::kernels::SAS)?;
        Ok(Self { div_grad_u: k.func("sasDivGradU")?, source: k.func("sasSource")? })
    }
}

/// At least `want` elements (SST's per-cell buffers carry halo room the
/// kernels never read, SPEC-LIT 139.6).
fn expect_len<T>(buf: &DevBuf<T>, want: usize, what: &str) -> Result<()> {
    if buf.len() < want {
        Err(Error::Config(format!(
            "kOmegaSSTSAS: `{what}` has {} elements, expected {want}",
            buf.len()
        )))
    } else {
        Ok(())
    }
}

/// `u2 = |U''|`, the magnitude of the Gauss divergence of the
/// face-interpolated cell velocity gradient - SPEC-LIT §164.2.
pub fn sas_div_grad_u(
    gpu: &Gpu,
    k: &SasKernels,
    u2: &mut DevBuf<Scalar>,
    grad_u: &DevBuf<Tensor>,
    m: &GpuMesh,
) -> Result<()> {
    let n = m.n_cells;
    if n == 0 {
        return Ok(());
    }
    expect_len(u2, n, "u2")?;
    expect_len(grad_u, n, "grad_u")?;
    let nl = n as Label;
    let f = k.div_grad_u.clone();
    unsafe {
        gpu.stream()
            .launch_builder(&f)
            .arg(u2)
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

// ==========================================================================
//  The source
// ==========================================================================

/// `Q_SAS` and what it stands on, resident on the device. Attached to an SST
/// model with [`crate::models::KOmegaSst::set_sas`]; allocates nothing in an
/// outer iteration.
pub struct SasSource {
    kern: SasKernels,
    fld: FieldKernels,
    coeffs: SasCoeffs,
    kappa: Scalar,
    /// `[n_cells]` `V^(1/3)`, computed once on the host. On a mesh one cell
    /// deep it contains the arbitrary depth (§164.2).
    delta: DevBuf<Scalar>,
    /// `[n_cells]` `|U''|` and `Q_SAS` of the last correction.
    u2: DevBuf<Scalar>,
    q: DevBuf<Scalar>,
    force_u2: Option<Scalar>,
}

impl SasSource {
    /// `kappa` is the case's wall-function kappa (§15.6: one constant, one
    /// value).
    pub fn new(
        gpu: &Gpu,
        hm: &HostMesh,
        mesh: &GpuMesh,
        coeffs: SasCoeffs,
        kappa: Scalar,
    ) -> Result<Self> {
        if !(kappa > 0.0 && kappa.is_finite()) {
            return Err(Error::Config(format!(
                "kOmegaSSTSAS: kappa = {kappa} must be finite and positive; it is the wall \
                 functions' kappa (SPEC-LIT 164.3)"
            )));
        }
        let n = mesh.n_cells;
        if hm.v.len() != n {
            return Err(Error::Config(format!(
                "kOmegaSSTSAS: the host mesh has {} cell volumes, the device mesh {n} cells",
                hm.v.len()
            )));
        }
        #[allow(clippy::unnecessary_cast)]
        let mut delta: Vec<Scalar> = hm.v.iter().map(|&v| (v as f64).cbrt() as Scalar).collect();
        delta.resize(n.max(1), 0.0);
        Ok(Self {
            kern: SasKernels::new(gpu)?,
            fld: FieldKernels::new(gpu)?,
            coeffs,
            kappa,
            delta: gpu.upload(&delta)?,
            u2: gpu.zeros(n.max(1))?,
            q: gpu.zeros(n.max(1))?,
            force_u2: None,
        })
    }

    pub fn coeffs(&self) -> &SasCoeffs {
        &self.coeffs
    }
    pub fn kappa(&self) -> Scalar {
        self.kappa
    }
    /// `[n_cells]` `|U''|` as the last correction used it.
    pub fn u2(&self) -> &DevBuf<Scalar> {
        &self.u2
    }
    /// `[n_cells]` `Q_SAS` as the last correction added it, per unit density.
    pub fn q(&self) -> &DevBuf<Scalar> {
        &self.q
    }
    /// `[n_cells]` `V^(1/3)`.
    pub fn delta(&self) -> &DevBuf<Scalar> {
        &self.delta
    }

    /// Replace the computed `|U''|` with a constant, or `None` to compute it.
    /// A test instrument in the manner of `KOmegaSst::force_f1`: not a
    /// modelling switch, and no case dictionary reaches it.
    #[doc(hidden)]
    pub fn force_u2(&mut self, u2: Option<Scalar>) {
        self.force_u2 = u2;
    }

    /// `|U''|` from the current cell velocity gradient.
    pub fn update_u2(&mut self, gpu: &Gpu, mesh: &GpuMesh, grad_u: &DevBuf<Tensor>) -> Result<()> {
        sas_div_grad_u(gpu, &self.kern, &mut self.u2, grad_u, mesh)?;
        if let Some(v) = self.force_u2 {
            set_field(gpu, &self.fld, &mut self.u2, v, mesh.n_cells)?;
        }
        Ok(())
    }

    /// `su += Q_SAS` where it is positive, and `q = Q_SAS` everywhere. Every
    /// input is the start-of-step value the omega equation's other sources
    /// read (§164.2).
    #[allow(clippy::too_many_arguments)]
    pub fn add_source(
        &mut self,
        gpu: &Gpu,
        su: &mut DevBuf<Scalar>,
        k: &DevBuf<Scalar>,
        omega: &DevBuf<Scalar>,
        grad_k: &DevBuf<Vec3>,
        grad_omega: &DevBuf<Vec3>,
        s: &DevBuf<Scalar>,
        beta_b: &DevBuf<Scalar>,
        gamma_b: &DevBuf<Scalar>,
        beta_star: Scalar,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        expect_len(su, n, "su")?;
        expect_len(&self.q, n, "q")?;
        expect_len(k, n, "k")?;
        expect_len(omega, n, "omega")?;
        expect_len(grad_k, n, "grad_k")?;
        expect_len(grad_omega, n, "grad_omega")?;
        expect_len(s, n, "s")?;
        expect_len(beta_b, n, "beta_b")?;
        expect_len(gamma_b, n, "gamma_b")?;
        let c = self.coeffs;
        #[allow(clippy::unnecessary_cast)]
        let cmu_quarter = (beta_star as f64).powf(0.25) as Scalar;
        let nl = n as Label;
        let f = self.kern.source.clone();
        unsafe {
            gpu.stream()
                .launch_builder(&f)
                .arg(su)
                .arg(&mut self.q)
                .arg(k)
                .arg(omega)
                .arg(grad_k)
                .arg(grad_omega)
                .arg(s)
                .arg(&self.u2)
                .arg(beta_b)
                .arg(gamma_b)
                .arg(&self.delta)
                .arg(&beta_star)
                .arg(&cmu_quarter)
                .arg(&self.kappa)
                .arg(&c.zeta2)
                .arg(&c.sigma_phi)
                .arg(&c.c)
                .arg(&c.cs)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }
}

// ==========================================================================
//  The host twin
// ==========================================================================

/// `cuda/sas.cu`'s arithmetic on the host, in f64 in both builds and in the
/// kernels' own expression order. Nothing here calls the device.
pub mod twin {
    use crate::mesh::{HostMesh, PatchKind};
    use crate::{Label, Vec3};

    /// What `sasSource` is launched with, beside the per-cell inputs.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct Coeffs64 {
        pub zeta2: f64,
        pub sigma_phi: f64,
        pub c: f64,
        pub cs: f64,
        pub kappa: f64,
        pub beta_star: f64,
    }

    /// One cell's inputs.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct QInputs {
        pub k: f64,
        pub omega: f64,
        pub grad_k: [f64; 3],
        pub grad_omega: [f64; 3],
        pub s: f64,
        pub u2: f64,
        pub beta_b: f64,
        pub gamma_b: f64,
        pub delta: f64,
    }

    /// The source, its two terms, the magnitude a tolerance scales with
    /// (`|T1| + |T2|`) and which side of each maximum the cell took.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct QTerms {
        pub q: f64,
        pub t1: f64,
        pub t2: f64,
        pub abs: f64,
        /// `Some(true)`: `L_vK` is its lower limit; `Some(false)`:
        /// `kappa S/|U''|`; `None`: not evaluated.
        pub lvk_branch: Option<bool>,
        /// `Some(true)`: `T2` reads `grad omega`; `Some(false)`: `grad k`.
        pub t2_branch: Option<bool>,
    }

    /// `C_s sqrt(kappa zeta2/(beta/beta* - gamma)) Delta`, (164.3)'s second
    /// argument.
    pub fn l_min(cs: f64, kappa: f64, zeta2: f64, beta_b: f64, gamma_b: f64, beta_star: f64, delta: f64) -> f64 {
        let den = beta_b / beta_star - gamma_b;
        cs * (kappa * zeta2 / den).sqrt() * delta
    }

    /// `L_vK`, (164.3), for `s, u2 > 0`.
    pub fn l_vk(kappa: f64, s: f64, u2: f64, l_min: f64) -> f64 {
        (kappa * s / u2).max(l_min)
    }

    /// `sasSource`'s per-cell value, (164.1)-(164.3).
    pub fn q_sas(c: &Coeffs64, x: &QInputs) -> QTerms {
        let mut out = QTerms { q: 0.0, t1: 0.0, t2: 0.0, abs: 0.0, lvk_branch: None, t2_branch: None };
        if x.omega <= 0.0 {
            return out;
        }
        let kc = x.k.max(0.0);
        if x.s > 0.0 && x.u2 > 0.0 {
            let l = kc.sqrt() / (c.beta_star.powf(0.25) * x.omega);
            let lm = l_min(c.cs, c.kappa, c.zeta2, x.beta_b, x.gamma_b, c.beta_star, x.delta);
            let lvk = l_vk(c.kappa, x.s, x.u2, lm);
            let r = l / lvk;
            out.t1 = c.zeta2 * c.kappa * x.s * x.s * r * r;
            out.lvk_branch = Some(lm > c.kappa * x.s / x.u2);
        }
        let sq = |v: [f64; 3]| v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        let tw = sq(x.grad_omega) / (x.omega * x.omega);
        let tk = if kc > 0.0 { sq(x.grad_k) / (kc * kc) } else { 0.0 };
        out.t2 = c.c * (2.0 * kc / c.sigma_phi) * tw.max(tk);
        out.t2_branch = Some(tw > tk);
        out.abs = out.t1.abs() + out.t2.abs();
        out.q = (out.t1 - out.t2).max(0.0);
        out
    }

    /// `sasDivGradU` over a whole mesh: `laplacian(U)`, its magnitude, and
    /// per cell the sum of the absolute terms over `V` (a tolerance's scale).
    /// `grad_u[c][i][j] = dU_j/dx_i`.
    #[allow(clippy::unnecessary_cast)]
    pub fn div_grad_u(hm: &HostMesh, grad_u: &[[[f64; 3]; 3]]) -> (Vec<[f64; 3]>, Vec<f64>, Vec<f64>) {
        let n = hm.n_cells;
        let mut lap = vec![[0.0f64; 3]; n];
        let mut abs = vec![0.0f64; n];
        let mut add = |c: usize, sg: f64, s: &Vec3, t: &[[f64; 3]; 3]| {
            let s = [s.x as f64, s.y as f64, s.z as f64];
            for j in 0..3 {
                for i in 0..3 {
                    lap[c][j] += sg * s[i] * t[i][j];
                    abs[c] += (s[i] * t[i][j]).abs();
                }
            }
        };
        for f in 0..hm.n_internal_faces {
            let (p, q) = (hm.owner[f] as usize, hm.neighbour[f] as usize);
            let w = hm.weights[f] as f64;
            let mut t = [[0.0f64; 3]; 3];
            for (i, row) in t.iter_mut().enumerate() {
                for (j, v) in row.iter_mut().enumerate() {
                    *v = w * grad_u[p][i][j] + (1.0 - w) * grad_u[q][i][j];
                }
            }
            add(p, 1.0, &hm.sf[f], &t);
            add(q, -1.0, &hm.sf[f], &t);
        }
        for b in 0..hm.n_boundary_faces {
            if hm.b_kind[b] == PatchKind::Empty as Label {
                continue;
            }
            let c = hm.b_face_cells[b] as usize;
            add(c, 1.0, &hm.b_sf[b], &grad_u[c]);
        }
        let mut mag = vec![0.0f64; n];
        for c in 0..n {
            let rv = 1.0 / hm.v[c] as f64;
            for x in &mut lap[c] {
                *x *= rv;
            }
            abs[c] *= rv;
            mag[c] = (lap[c][0] * lap[c][0] + lap[c][1] * lap[c][1] + lap[c][2] * lap[c][2]).sqrt();
        }
        (lap, mag, abs)
    }
}

// ==========================================================================
//  Tests
// ==========================================================================

/// T-S2's meshes and fields, shared with the registry's pair test and the
/// capture gate.
#[cfg(test)]
pub(crate) mod fixture {
    use super::*;
    use crate::field::{BcKind, GpuScalarField, GpuSurfaceScalarField, GpuVectorField};
    use crate::field_setup::{NutRoughness, WallFaces};
    use crate::models::KOmegaSst;
    use crate::turbulence::{FlowState, TurbulenceControls};
    use crate::wallfunctions::WallFunctionCoeffs;

    /// A unit block with `y` graded `ey`:1, every patch a plain `patch`
    /// (`k_omega_2006.rs`'s T-A4 construction).
    pub fn block(n: [usize; 3], ey: Scalar) -> Result<HostMesh> {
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

    /// The contract's velocity shape with the amplitudes that meet T-S2's
    /// coverage lines on all three meshes: at 1, 1, 0.3, 0.2, 1 no cell
    /// reaches `L_vK`'s lower limit.
    pub fn u_of(p: Vec3) -> Vec3 {
        let (x, y, z) = (p.x, p.y, p.z);
        Vec3::new(
            0.1 * (2.0 * x).sin() * y.cos() - 1.7 * y * y,
            0.9 * x * z - 0.7 * z.sin(),
            0.2 * y * z.cos(),
        )
    }
    pub fn k_of(p: Vec3) -> Scalar {
        0.01 * (1.0 + 0.5 * (3.0 * p.x + p.y).sin())
    }
    pub fn w_of(p: Vec3) -> Scalar {
        5.0 * (1.0 + 0.4 * (2.0 * p.y - p.z).cos())
    }

    /// `U` at the cells and the boundary faces, and `phi = U(x_f) . S_f`.
    pub struct Flow {
        pub u: GpuVectorField,
        pub phi: GpuSurfaceScalarField,
    }
    impl Flow {
        pub fn new(gpu: &Gpu, hm: &HostMesh, mesh: &GpuMesh, at: &dyn Fn(Vec3) -> Vec3) -> Result<Self> {
            let dot = |a: Vec3, b: &Vec3| a.x * b.x + a.y * b.y + a.z * b.z;
            let flux = |c: &[Vec3], s: &[Vec3]| -> Vec<Scalar> {
                c.iter().zip(s).map(|(&c, s)| dot(at(c), s)).collect()
            };
            let mut u = GpuVectorField::zeros(gpu, mesh, "U")?;
            gpu.write(&mut u.f, &hm.c[..hm.n_cells].iter().map(|&p| at(p)).collect::<Vec<_>>())?;
            gpu.write(&mut u.bf, &hm.b_cf.iter().map(|&p| at(p)).collect::<Vec<_>>())?;
            let mut phi = GpuSurfaceScalarField::zeros(gpu, mesh, "phi")?;
            gpu.write(&mut phi.f, &flux(&hm.cf[..hm.n_internal_faces], &hm.sf))?;
            gpu.write(&mut phi.bf, &flux(&hm.b_cf, &hm.b_sf))?;
            Ok(Self { u, phi })
        }
        pub fn state(&self) -> FlowState<'_> {
            FlowState::new(&self.u, &self.phi, 1e-3)
        }
    }

    /// `at` in the cells and as fixedValue on every boundary face.
    fn write_field(gpu: &Gpu, hm: &HostMesh, f: &mut GpuScalarField, at: fn(Vec3) -> Scalar) -> Result<()> {
        let nbf = hm.n_boundary_faces;
        let b: Vec<Scalar> = hm.b_cf.iter().map(|&p| at(p)).collect();
        gpu.write(&mut f.f, &hm.c[..hm.n_cells].iter().map(|&p| at(p)).collect::<Vec<_>>())?;
        gpu.write(&mut f.bf, &b)?;
        gpu.write(&mut f.ref_value, &b)?;
        gpu.write(&mut f.fr, &vec![1.0 as Scalar; nbf])?;
        gpu.write(&mut f.bc_kind, &vec![BcKind::FixedValue as Label; nbf])
    }
    /// T-S2's `k` and `omega` written into a model.
    pub fn write_state(gpu: &Gpu, hm: &HostMesh, m: &mut KOmegaSst) -> Result<()> {
        write_field(gpu, hm, m.k_mut(), k_of)?;
        write_field(gpu, hm, m.omega_mut(), w_of)
    }

    /// `k_omega_sst.rs`'s transient, unrelaxed controls; under single, the
    /// house single input setting (1e-6 in at most 100 sweeps).
    pub fn decay_controls(dt: Scalar) -> TurbulenceControls {
        let mut ctrl = TurbulenceControls {
            steady: false,
            delta_t: dt,
            k_relax: 1.0,
            eps_relax: 1.0,
            nut_max_coeff: 1e8,
            ..Default::default()
        };
        ctrl.k_solver.tolerance = if cfg!(feature = "single") { 1e-6 } else { 1e-14 };
        if cfg!(feature = "single") {
            ctrl.k_solver.max_iter = 100;
        }
        ctrl.k_solver.rel_tol = 0.0;
        ctrl.k_solver.report_residuals = false;
        ctrl.epsilon_solver = ctrl.k_solver;
        ctrl
    }

    /// An SST model with no wall anywhere, `F1` forced, and SAS attached
    /// when `sas` says so.
    pub fn model<'m>(
        gpu: &Gpu,
        hm: &HostMesh,
        mesh: &'m GpuMesh,
        ctrl: TurbulenceControls,
        f1: Scalar,
        sas: Option<SasCoeffs>,
    ) -> Result<KOmegaSst<'m>> {
        let y = gpu.upload(&vec![crate::walldistance::NO_WALL; hm.n_cells])?;
        let wall = WallFunctionCoeffs::default();
        let mut m = KOmegaSst::new(
            gpu,
            hm,
            mesh,
            KOmegaSstCoeffs::default(),
            ctrl,
            wall,
            &WallFaces::none(hm.n_boundary_faces),
            &y,
            &NutRoughness::none(hm.n_boundary_faces),
        )?;
        m.force_f1(Some(f1));
        if let Some(c) = sas {
            m.set_sas(Some(SasSource::new(gpu, hm, mesh, c, wall.kappa)?))?;
        }
        Ok(m)
    }
}

#[cfg(test)]
#[allow(clippy::unnecessary_cast)]
mod tests {
    use super::fixture::{block, decay_controls, model, write_state, Flow};
    use super::twin::{self, Coeffs64, QInputs};
    use super::*;
    use crate::models::KOmegaSst;
    use crate::precision::roundoff_tol;

    fn gpu() -> Option<Gpu> {
        Gpu::new(0).ok()
    }
    fn v64(v: &Vec3) -> [f64; 3] {
        [v.x as f64, v.y as f64, v.z as f64]
    }
    fn g64(t: &Tensor) -> [[f64; 3]; 3] {
        let f = |v: Scalar| v as f64;
        [
            [f(t.xx), f(t.xy), f(t.xz)],
            [f(t.yx), f(t.yy), f(t.yz)],
            [f(t.zx), f(t.zy), f(t.zz)],
        ]
    }
    fn bits(v: &[Scalar]) -> Vec<u64> {
        v.iter().map(|x| u64::from(x.to_bits())).collect()
    }
    /// The twin's constants as the device was handed them.
    fn coeffs64(c: &SasCoeffs, kappa: Scalar, beta_star: Scalar) -> Coeffs64 {
        Coeffs64 {
            zeta2: c.zeta2 as f64,
            sigma_phi: c.sigma_phi as f64,
            c: c.c as f64,
            cs: c.cs as f64,
            kappa: kappa as f64,
            beta_star: beta_star as f64,
        }
    }
    /// The published numbers as f64, the same in both builds.
    const D: Coeffs64 =
        Coeffs64 { zeta2: 3.51, sigma_phi: 2.0 / 3.0, c: 2.0, cs: 0.11, kappa: 0.41, beta_star: 0.09 };

    /// T-S1: the twin's closed forms - the log layer, the limiter, the exact
    /// zeros and the coefficient refusals. No device.
    #[test]
    fn twin_closed_forms() {
        let rel = |a: f64, b: f64| (a / b - 1.0).abs();
        // (a) An equilibrium log layer at F1 = 1, u_tau = 1.
        let y = 0.1f64;
        let sb = D.beta_star.sqrt();
        let log = QInputs {
            k: 1.0 / sb,
            omega: 1.0 / (sb * D.kappa * y),
            grad_k: [0.0; 3],
            grad_omega: [0.0, -1.0 / (sb * D.kappa * y * y), 0.0],
            s: 1.0 / (D.kappa * y),
            u2: 1.0 / (D.kappa * y * y),
            beta_b: 0.075,
            gamma_b: 5.0 / 9.0,
            delta: 0.01,
        };
        let l = log.k.sqrt() / (D.beta_star.powf(0.25) * log.omega);
        let lm = twin::l_min(D.cs, D.kappa, D.zeta2, log.beta_b, log.gamma_b, D.beta_star, log.delta);
        let lvk = twin::l_vk(D.kappa, log.s, log.u2, lm);
        println!("T-S1(a): L {l:.17e}, L_vK {lvk:.17e}, kappa y {:.17e}, L_min {lm:.6e}", D.kappa * y);
        assert!(rel(l, D.kappa * y) <= 1e-15 && rel(lvk, D.kappa * y) <= 1e-15, "L {l:e}, L_vK {lvk:e}");
        let t = twin::q_sas(&D, &log);
        assert!(rel(t.t1 / t.t2, 0.42804878048780487) <= 1e-14, "T1/T2 = {:.17}", t.t1 / t.t2);
        assert_eq!(t.q, 0.0, "the log layer must be left to SST");

        // (b) The limiter over Delta at the two ends of the blend.
        for (beta, gamma, want) in
            [(0.075, 5.0 / 9.0, 0.25037411208030275), (0.0828, 0.44, 0.1904660402801507)]
        {
            let v = twin::l_min(D.cs, D.kappa, D.zeta2, beta, gamma, D.beta_star, 1.0);
            assert!(rel(v, want) <= 1e-14, "L_min/Delta = {v:.17} against {want:.17}");
        }

        // (c) Exact zeros.
        let live = QInputs { grad_omega: [0.0; 3], ..log };
        assert!(twin::q_sas(&D, &live).q > 0.0, "the control state must have a source");
        assert_eq!(twin::q_sas(&Coeffs64 { zeta2: 0.0, ..D }, &live).q, 0.0);
        assert_eq!(twin::q_sas(&D, &QInputs { s: 0.0, ..live }).q, 0.0);
        assert_eq!(twin::q_sas(&D, &QInputs { u2: 0.0, ..live }).q, 0.0);
        assert_eq!(twin::q_sas(&D, &QInputs { omega: 0.0, ..live }).q, 0.0);
        assert_eq!(twin::q_sas(&D, &QInputs { omega: -1.0, ..live }).q, 0.0);
        let no_cs = twin::q_sas(&Coeffs64 { cs: 0.0, ..D }, &live);
        assert!(no_cs.q.is_finite() && no_cs.t1.is_finite(), "{no_cs:?}");

        // (d) The coefficient refusals.
        let sst = KOmegaSstCoeffs::default();
        let d = SasCoeffs::default();
        d.check(&sst).expect("the defaults are legal");
        SasCoeffs { zeta2: 0.0, ..d }.check(&sst).expect("zeta2 = 0 is legal");
        let nan = Scalar::NAN;
        let bad = [
            ("zeta2", SasCoeffs { zeta2: -1.0, ..d }, sst),
            ("C", SasCoeffs { c: -1.0, ..d }, sst),
            ("Cs", SasCoeffs { cs: -0.1, ..d }, sst),
            ("sigmaPhi", SasCoeffs { sigma_phi: 0.0, ..d }, sst),
            ("sigmaPhi", SasCoeffs { sigma_phi: -1.0, ..d }, sst),
            ("zeta2", SasCoeffs { zeta2: nan, ..d }, sst),
            ("sigmaPhi", SasCoeffs { sigma_phi: Scalar::INFINITY, ..d }, sst),
            ("C", SasCoeffs { c: nan, ..d }, sst),
            ("Cs", SasCoeffs { cs: nan, ..d }, sst),
            ("beta1/betaStar - gamma1", d, KOmegaSstCoeffs { gamma_1: 0.9, ..sst }),
            ("beta2/betaStar - gamma2", d, KOmegaSstCoeffs { gamma_2: 0.92, ..sst }),
        ];
        for (key, c, s) in bad {
            let e = c.check(&s).expect_err(key).to_string();
            println!("T-S1(d): {e}");
            assert!(e.contains(&format!("kOmegaSSTSASCoeffs: {key} = ")) && e.contains("164.3"), "{e}");
        }
    }

    /// `(q, u2)` of one correction, and everything the twin needs.
    struct Step {
        q: Vec<Scalar>,
        u2: Vec<Scalar>,
        x: Vec<QInputs>,
        grad_u: Vec<[[f64; 3]; 3]>,
        c: Coeffs64,
    }

    fn one_correct(gpu: &Gpu, hm: &HostMesh, mesh: &GpuMesh, flow: &Flow) -> Result<Step> {
        let n = hm.n_cells;
        let mut m = model(gpu, hm, mesh, decay_controls(1e-3), 0.3, Some(SasCoeffs::default()))?;
        write_state(gpu, hm, &mut m)?;
        m.initialise(gpu, &flow.state())?;
        gpu.sync()?;
        let (k, w) = (gpu.download(&m.k().f)?, gpu.download(&m.omega().f)?);
        m.correct(gpu, &flow.state())?;
        gpu.sync()?;
        let sas = m.sas().expect("attached");
        let (s, delta) = (gpu.download(m.s())?, gpu.download(sas.delta())?);
        let (gk, gw) = (gpu.download(m.grad_k())?, gpu.download(m.grad_omega())?);
        let (bb, gb) = (gpu.download(m.beta_b())?, gpu.download(m.gamma_b())?);
        let u2 = gpu.download(sas.u2())?[..n].to_vec();
        let x = (0..n)
            .map(|i| QInputs {
                k: k[i] as f64,
                omega: w[i] as f64,
                grad_k: v64(&gk[i]),
                grad_omega: v64(&gw[i]),
                s: s[i] as f64,
                u2: u2[i] as f64,
                beta_b: bb[i] as f64,
                gamma_b: gb[i] as f64,
                delta: delta[i] as f64,
            })
            .collect();
        Ok(Step {
            q: gpu.download(sas.q())?[..n].to_vec(),
            u2,
            x,
            grad_u: gpu.download(&m.core().grad_u)?[..n].iter().map(g64).collect(),
            c: coeffs64(sas.coeffs(), sas.kappa(), m.coeffs().beta_star),
        })
    }

    /// T-S2: both kernels against the host twin, per cell, on three meshes,
    /// with every branch taken, and the rerun bit for bit.
    #[test]
    fn device_matches_twin_per_cell() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };
        let tol = roundoff_tol(1e-13);
        let meshes = [
            ("4^3 block", block([4, 4, 4], 1.0)?),
            ("jittered 8^3", crate::solid::prototype::jittered_block(8, 0.25)?),
            ("graded 20:1 in y", block([5, 12, 4], 20.0)?),
        ];
        let mut misses = 0usize;
        for (name, hm) in &meshes {
            let n = hm.n_cells;
            let mesh = GpuMesh::upload(&gpu, hm)?;
            let flow = Flow::new(&gpu, hm, &mesh, &super::fixture::u_of)?;
            let a = one_correct(&gpu, hm, &mesh, &flow)?;
            let b = one_correct(&gpu, hm, &mesh, &flow)?;
            assert!(bits(&a.q) == bits(&b.q) && bits(&a.u2) == bits(&b.u2), "{name}: the rerun differs");

            let (_, mag, abs) = twin::div_grad_u(hm, &a.grad_u);
            let ratio = |dev: Scalar, tw: f64, scale: f64| {
                let (d, bound) = ((dev as f64 - tw).abs(), tol * (tw.abs() + scale));
                if d == 0.0 { 0.0 } else { d / bound }
            };
            let (mut worst_u2, mut worst_q) = (0.0f64, 0.0f64);
            let (mut on, mut off, mut lim, mut free, mut by_w, mut by_k) = (0, 0, 0, 0, 0, 0);
            let mut max_q = 0.0f64;
            for i in 0..n {
                let t = twin::q_sas(&a.c, &a.x[i]);
                let (ru, rq) = (ratio(a.u2[i], mag[i], abs[i]), ratio(a.q[i], t.q, t.abs));
                worst_u2 = worst_u2.max(ru);
                worst_q = worst_q.max(rq);
                if !(ru <= 1.0 && rq <= 1.0) {
                    misses += 1;
                    if misses <= 5 {
                        println!(
                            "T-S2 MISS {name} cell {i}: u2 {:e} against {:e}, q {:e} against {:e}, {:?}",
                            a.u2[i], mag[i], a.q[i], t.q, a.x[i]
                        );
                    }
                }
                max_q = max_q.max(t.q);
                on += usize::from(t.q > 0.0);
                off += usize::from(t.q == 0.0);
                lim += usize::from(t.lvk_branch == Some(true));
                free += usize::from(t.lvk_branch == Some(false));
                by_w += usize::from(t.t2_branch == Some(true));
                by_k += usize::from(t.t2_branch == Some(false));
            }
            println!(
                "T-S2 {name} ({n} cells): worst |d|/(tol(|v|+A)) u2 {worst_u2:.3e}, q {worst_q:.3e} \
                 (tol {tol:.1e}); q > 0 in {on}, q = 0 in {off}, max q {max_q:.4e}; L_vK at its lower \
                 limit in {lim}, kappa S/|U''| in {free}; T2 from grad omega in {by_w}, grad k in {by_k}"
            );
            assert!(4 * on >= n && 10 * off >= n, "{name}: q > 0 in {on}, q = 0 in {off} of {n}");
            assert!(lim >= 1 && free >= 1 && by_w >= 1 && by_k >= 1, "{name}: a branch is not taken");
        }
        assert_eq!(misses, 0, "T-S2: {misses} cell(s) outside the twin's tolerance (printed above)");
        Ok(())
    }

    /// Every array T-S3 compares.
    fn snapshot(gpu: &Gpu, m: &KOmegaSst) -> Result<Vec<(&'static str, Vec<u64>)>> {
        gpu.sync()?;
        let mut out = Vec::new();
        for (name, f) in m.named_fields() {
            out.push((name, bits(&gpu.download(&f.f)?)));
            out.push((name, bits(&gpu.download(&f.bf)?)));
        }
        Ok(out)
    }

    /// T-S3: SAS is SST bit for bit where `Q_SAS` is zero, and is not where
    /// it is positive.
    #[test]
    fn sas_is_sst_where_q_vanishes() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };
        let d = SasCoeffs::default();
        // (a), (c) T-S2's 4^3 fixture.
        let hm = block([4, 4, 4], 1.0)?;
        let mesh = GpuMesh::upload(&gpu, &hm)?;
        let flow = Flow::new(&gpu, &hm, &mesh, &super::fixture::u_of)?;
        let run = |sas: Option<SasCoeffs>, steps: usize| -> Result<Vec<(&'static str, Vec<u64>)>> {
            let mut m = model(&gpu, &hm, &mesh, decay_controls(1e-3), 0.3, sas)?;
            write_state(&gpu, &hm, &mut m)?;
            m.initialise(&gpu, &flow.state())?;
            for _ in 0..steps {
                m.correct(&gpu, &flow.state())?;
            }
            snapshot(&gpu, &m)
        };
        assert!(run(None, 5)? == run(Some(SasCoeffs { zeta2: 0.0, ..d }), 5)?, "(a) zeta2 = 0 moved SST");
        let (sst, sas) = (run(None, 1)?, run(Some(d), 1)?);
        let moved = sst[2].1.iter().zip(&sas[2].1).filter(|(a, b)| a != b).count();
        println!("T-S3(c): omega differs in {moved} of {} cells after one correct", hm.n_cells);
        assert!(sst[2].0 == "omega" && moved > 0, "(c) the default source changed nothing");

        // (b) Decaying isotropic turbulence: U = 0, so S = 0 exactly.
        let hm = quiet_box();
        let mesh = GpuMesh::upload(&gpu, &hm)?;
        let still = Flow::new(&gpu, &hm, &mesh, &|_| Vec3::ZERO)?;
        for f1 in [1.0 as Scalar, 0.0] {
            let decay = |sas: Option<SasCoeffs>| -> Result<Vec<(&'static str, Vec<u64>)>> {
                let mut m = model(&gpu, &hm, &mesh, decay_controls(0.02), f1, sas)?;
                gpu.write(&mut m.k_mut().f, &vec![1.0 as Scalar; hm.n_cells])?;
                gpu.write(&mut m.omega_mut().f, &vec![2.0 as Scalar; hm.n_cells])?;
                m.initialise(&gpu, &still.state())?;
                for _ in 0..200 {
                    m.correct(&gpu, &still.state())?;
                }
                snapshot(&gpu, &m)
            };
            assert!(decay(None)? == decay(Some(d))?, "(b) F1 = {f1}: SAS moved a decay with S = 0");
        }
        Ok(())
    }

    /// `k_omega_sst.rs`'s closed 4x4x1 box, cells 0.25 on a side.
    fn quiet_box() -> HostMesh {
        let (mut m, points, faces) =
            crate::mesh::topology::tests::box_mesh([4, 4, 1], Vec3::new(0.25, 0.25, 0.25));
        m.compute_geometry(&points, &faces).expect("geometry");
        m.build_cell_face_maps();
        m
    }

    /// T-S4: `|U''|` of a quadratic `U` is exact in the cells two layers from
    /// every boundary. `b x z` is harmonic, so a divergence over the wrong
    /// index and a Frobenius norm of the second derivative both show
    /// (SPEC-LIT §164.4's table gives their values).
    #[test]
    fn u2_is_exact_for_a_quadratic_field() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };
        let tol = roundoff_tol(1e-13);
        let hm = block([8, 8, 8], 1.0)?;
        let mesh = GpuMesh::upload(&gpu, &hm)?;
        let u = |p: Vec3| Vec3::new(1.5 * p.y * p.y, 0.7 * p.x * p.z, -0.8 * p.z * p.z);
        let flow = Flow::new(&gpu, &hm, &mesh, &u)?;
        let fv = crate::fv::FvKernels::new(&gpu)?;
        let mut grad_u: DevBuf<Tensor> = gpu.zeros(mesh.n_local())?;
        crate::fv::fvc_grad_vector(&gpu, &fv, &mut grad_u, &flow.u, &mesh)?;
        let mut sas = SasSource::new(&gpu, &hm, &mesh, SasCoeffs::default(), 0.41)?;
        sas.update_u2(&gpu, &mesh, &grad_u)?;
        gpu.sync()?;
        let u2 = gpu.download(sas.u2())?;
        let g: Vec<_> = gpu.download(&grad_u)?[..hm.n_cells].iter().map(g64).collect();
        let (_, _, abs) = twin::div_grad_u(&hm, &g);
        let inside = |v: Scalar| (2..=5).contains(&((v * 8.0) as usize));
        let (mut n_in, mut e_in, mut r_in, mut e_out) = (0, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..hm.n_cells {
            let c = hm.c[i];
            let e = (u2[i] as f64 - 3.4).abs();
            if inside(c.x) && inside(c.y) && inside(c.z) {
                n_in += 1;
                e_in = e_in.max(e);
                r_in = r_in.max(e / (tol * abs[i]));
            } else {
                e_out = e_out.max(e);
            }
        }
        println!(
            "T-S4: worst |u2 - 3.4| {e_in:.3e} in the {n_in} exact cells ({r_in:.3e} of tol A), \
             {e_out:.4e} elsewhere (recorded)"
        );
        assert_eq!(n_in, 64);
        assert!(r_in <= 1.0, "T-S4: |u2 - 3.4| is {r_in:.3e} times tol A (tol {tol:.1e})");
        Ok(())
    }

    /// T-S5: homogeneous shear, `U = (S y, 0, 0)`: SAS holds the equilibrium
    /// `omega* = S/sqrt(beta*)`, `nu_t* = den S L_vK^2/(zeta2 kappa)`, which
    /// is `(C_s Delta)^2 S` at `L_vK`'s lower limit (SPEC-LIT (164.5)-(164.6)).
    /// Plain SST grows from the same start: past `100 k*` in both builds. That
    /// it is still there after 250 steps is asserted in f64 and printed as
    /// MISSED under single when it is not (SPEC-LIT §164.4).
    #[test]
    fn homogeneous_shear_reaches_the_closed_form_equilibrium() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };
        let bar = if cfg!(feature = "single") { 1e-4 } else { 1e-10 };
        let hm = quiet_box();
        let mesh = GpuMesh::upload(&gpu, &hm)?;
        let shear = 5.0f64;
        let flow = Flow::new(&gpu, &hm, &mesh, &|p| Vec3::new(5.0 * p.y, 0.0, 0.0))?;
        let sst = KOmegaSstCoeffs::default();

        /// What |U''| is held at: a value that puts `L_vK` on its lower limit
        /// or at twice it, or the computed one.
        enum U2 {
            AtLimit,
            TwiceTheLimit,
            Computed,
        }
        /// One step's `[min, max]` of k and of omega, and the two solves.
        type Row = (usize, [f64; 2], [f64; 2], [crate::solver::SolverPerformance; 2]);
        type Run = ([f64; 3], [Vec<Scalar>; 3], Vec<Row>);
        let range = |v: &[Scalar]| {
            v.iter().fold([f64::INFINITY, 0.0], |a, &x| [a[0].min(x as f64), a[1].max(x as f64)])
        };
        let run = |f1: Scalar, sas: Option<SasCoeffs>, u2: U2| -> Result<Run> {
            let mut m = model(&gpu, &hm, &mesh, decay_controls(1.0), f1, sas)?;
            let c = coeffs64(&sas.unwrap_or_default(), 0.41, sst.beta_star);
            let (b, g) = if f1 == 1.0 { (sst.beta_1, sst.gamma_1) } else { (sst.beta_2, sst.gamma_2) };
            let (b, g) = (b as f64, g as f64);
            let lm = twin::l_min(c.cs, c.kappa, c.zeta2, b, g, c.beta_star, 0.25);
            let mut lvk = lm;
            if let Some(x) = m.sas_mut() {
                let delta = gpu.download(x.delta())?;
                assert!(delta.iter().all(|&d| (d as f64 - 0.25).abs() <= 1e-6), "{delta:?}");
                match u2 {
                    U2::AtLimit => x.force_u2(Some(1e30)),
                    U2::TwiceTheLimit => {
                        let v = (c.kappa * shear / (2.0 * lm)) as Scalar;
                        x.force_u2(Some(v));
                        lvk = twin::l_vk(c.kappa, shear, v as f64, lm);
                    }
                    U2::Computed => {}
                }
            }
            let den = b / c.beta_star - g;
            let w_eq = shear / c.beta_star.sqrt();
            let k_eq = den * shear * shear * lvk * lvk / (c.zeta2 * c.kappa * c.beta_star.sqrt());
            gpu.write(&mut m.k_mut().f, &vec![(10.0 * k_eq) as Scalar; hm.n_cells])?;
            gpu.write(&mut m.omega_mut().f, &vec![(0.5 * w_eq) as Scalar; hm.n_cells])?;
            m.initialise(&gpu, &flow.state())?;
            let trace = matches!(u2, U2::Computed);
            let mut history = Vec::new();
            for step in 1..=250 {
                let (pw, pk) = m.correct(&gpu, &flow.state())?;
                if !trace {
                    continue;
                }
                gpu.sync()?;
                let (k, w) = (gpu.download(&m.k().f)?, gpu.download(&m.omega().f)?);
                history.push((step, range(&k), range(&w), [pw, pk]));
            }
            gpu.sync()?;
            Ok((
                [k_eq, w_eq, k_eq / w_eq],
                [gpu.download(&m.k().f)?, gpu.download(&m.omega().f)?, gpu.download(&m.nut().f)?],
                history,
            ))
        };

        let d = SasCoeffs::default();
        let cases = [
            ("(a) F1 = 1", 1.0, d, U2::AtLimit, 0.00378125),
            ("(a) F1 = 0", 0.0, d, U2::AtLimit, 0.00378125),
            ("(b) F1 = 1", 1.0, d, U2::TwiceTheLimit, 0.015125),
            ("(b) F1 = 0", 0.0, d, U2::TwiceTheLimit, 0.015125),
            ("(c) Cs 0.22, F1 = 1", 1.0, SasCoeffs { cs: 0.22, ..d }, U2::AtLimit, 0.015125),
        ];
        let mut misses = 0usize;
        for (name, f1, c, u2, nut_want) in cases {
            let (eq, got, _) = run(f1, Some(c), u2)?;
            assert!((eq[2] / nut_want - 1.0).abs() < 1e-6, "{name}: nu_t* {} against {nut_want}", eq[2]);
            let worst: Vec<f64> = (0..3)
                .map(|j| got[j].iter().map(|&v| (v as f64 / eq[j] - 1.0).abs()).fold(0.0, f64::max))
                .collect();
            println!(
                "T-S5 {name}: |k/k* - 1| {:.3e}, |omega/omega* - 1| {:.3e}, |nu_t/nu_t* - 1| {:.3e} \
                 (bar {bar:.0e})",
                worst[0], worst[1], worst[2]
            );
            misses += worst.iter().filter(|&&e| !(e <= bar)).count();
        }
        // The pair: SST alone grows; so does SAS on its own |U''|, which a
        // linear shear makes zero up to rounding (printed, not asserted).
        for (name, sas) in [("SST", None), ("SAS, |U''| computed", Some(d))] {
            let (eq, _, history) = run(1.0, sas, U2::Computed)?;
            // The step k first falls tenfold in one go, if it does.
            if let Some(i) = (1..250).find(|&i| history[i].1[0] < 0.1 * history[i - 1].1[0]) {
                for r in &history[i.saturating_sub(2)..(i + 2).min(250)] {
                    println!(
                        "T-S5 {name}: step {}, min k/k* {:.3e}, max omega/omega* {:.3e}; omega solve \
                         {} sweeps, converged {}; k solve {} sweeps, converged {}",
                        r.0, r.1[0] / eq[0], r.2[1] / eq[1], r.3[0].n_iterations, r.3[0].converged,
                        r.3[1].n_iterations, r.3[1].converged
                    );
                }
            }
            let grown = history.iter().find(|r| r.1[0] > 100.0 * eq[0]).map(|r| r.0);
            let last = history[249].1[0] / eq[0];
            println!("T-S5 {name}: k > 100 k* first at step {grown:?}; min k/k* at step 250 {last:.3e}");
            if sas.is_none() {
                assert!(grown.is_some(), "plain SST must grow from this start");
                if last > 100.0 {
                    continue;
                }
                println!("T-S5 MISSED {name}: min k/k* at step 250 is {last:.3e}, bar > 100");
                assert!(cfg!(feature = "single"), "T-S5 {name}: k/k* = {last:e} at step 250");
            }
        }
        assert_eq!(misses, 0, "T-S5: {misses} value(s) outside {bar:e} (printed above)");
        Ok(())
    }

    /// An exchange that is never called: the refusal is made before it is used.
    struct NeverCalled;

    #[rustfmt::skip]
    impl crate::distflow::FlowExchange for NeverCalled {
        fn field(&mut self, _: &Gpu, _: &FieldKernels, _: &mut crate::field::GpuScalarField, _: &GpuMesh) -> Result<()> { unreachable!() }
        fn field_vector(&mut self, _: &Gpu, _: &FieldKernels, _: &mut crate::field::GpuVectorField, _: &GpuMesh) -> Result<()> { unreachable!() }
        fn cells(&mut self, _: &Gpu, _: &mut DevBuf<Scalar>) -> Result<()> { unreachable!() }
        fn cells_vector(&mut self, _: &Gpu, _: &mut DevBuf<Vec3>) -> Result<()> { unreachable!() }
        fn cells_label(&mut self, _: &Gpu, _: &mut DevBuf<Label>) -> Result<()> { unreachable!() }
        fn max(&mut self, _: Scalar) -> Result<Scalar> { unreachable!() }
        fn any(&mut self, _: bool) -> Result<bool> { unreachable!() }
        fn owner_value(&mut self, _: Option<Scalar>) -> Result<Scalar> { unreachable!() }
        fn local_of_global(&self, _: usize) -> Option<usize> { unreachable!() }
        fn world_mean(&mut self, _: Scalar, _: usize) -> Result<Scalar> { unreachable!() }
        fn world_mean_exact(&mut self, _: &Gpu, _: &DevBuf<Scalar>, _: usize, _: usize) -> Result<Scalar> { unreachable!() }
    }

    /// T-S7: R1 beside each other attachment, R2 in the rho form and under an
    /// exchange. R3 (`FSAS`) is `models::registry::tests`'.
    #[test]
    fn refusals() -> Result<()> {
        use crate::models::des::{DesBranch, DesCoeffs, DesLengthScale, HybridBackground, HybridDelta};
        use crate::models::k_omega_sst::SstDensity;
        use crate::models::{GammaControls, LangtryMenter, MenterGamma};
        let Some(gpu) = gpu() else {
            return Ok(());
        };
        let hm = block([4, 4, 4], 1.0)?;
        let mesh = GpuMesh::upload(&gpu, &hm)?;
        let n = hm.n_cells;
        let ctrl = decay_controls(1e-3);
        let y = gpu.upload(&vec![0.1 as Scalar; n])?;
        let gy = gpu.upload(&vec![Vec3::new(0.0, 1.0, 0.0); n])?;
        let sas = || SasSource::new(&gpu, &hm, &mesh, SasCoeffs::default(), 0.41);
        let plain = || model(&gpu, &hm, &mesh, ctrl, 0.3, None);

        // R1, once per attachment.
        let (mut des, mut lm, mut gm) = (plain()?, plain()?, plain()?);
        des.set_des(Some(DesLengthScale::new(
            &gpu, &mesh, &y, &gy, DesBranch::Ddes, HybridDelta::MaxEdge, HybridBackground::Sst, DesCoeffs::sst(),
        )?));
        lm.set_transition(Some(LangtryMenter::new(&gpu, &mesh, Default::default(), Default::default(), &y)?))?;
        let gc = GammaControls { gamma_solver: ctrl.k_solver, gamma_relax: 1.0, gamma_conv: ctrl.k_conv() };
        gm.set_gamma_transition(Some(MenterGamma::new(&gpu, &mesh, Default::default(), gc, &y, &gy)?))?;
        for (m, what) in [
            (&mut des, "a hybrid length scale (SPEC-LIT 57)"),
            (&mut lm, "the Langtry-Menter transition model (SPEC-LIT 88)"),
            (&mut gm, "the gamma transition model (SPEC-LIT 90)"),
        ] {
            let e = m.set_sas(Some(sas()?)).expect_err(what).to_string();
            println!("R1: {e}");
            assert!(
                e.contains("kOmegaSSTSAS: the scale-adaptive source (SPEC-LIT 164) cannot be attached beside")
                    && e.contains(what),
                "{e}"
            );
            assert!(m.sas().is_none(), "a refused source must not be attached");
        }

        // R2a: the rho form, refused before its density is looked at.
        let mut m = plain()?;
        m.set_sas(Some(sas()?))?;
        let flow = Flow::new(&gpu, &hm, &mesh, &|_| Vec3::ZERO)?;
        let rho = gpu.upload(&vec![1.0 as Scalar; n])?;
        let dens =
            SstDensity { rho: &rho, rho0: &rho, rho00: &rho, rho_face: &flow.phi, phi_volume: &flow.phi };
        let e = m.correct_rho(&gpu, &flow.state(), &dens).expect_err("R2a").to_string();
        println!("R2a: {e}");
        assert!(e.contains("the scale-adaptive source (SPEC-LIT 164)") && e.contains("SPEC-LIT 156"), "{e}");

        // R2b: a decomposed run; the f1 override of the fixture is removed
        // so that the SAS source alone is what is refused.
        m.force_f1(None);
        let e = m.set_exchange(&gpu, &hm, Some(Box::new(NeverCalled))).expect_err("R2b").to_string();
        println!("R2b: {e}");
        assert!(e.starts_with("distflow: ") && e.contains("the scale-adaptive source (SPEC-LIT 164)"), "{e}");
        Ok(())
    }
}
