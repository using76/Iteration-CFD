// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! kEqn, the one-equation subgrid kinetic-energy LES model - SPEC-LIT §162.4.
//!
//! Written from:
//!   Yoshizawa, *Phys. Fluids* 29 (1986) 2152-2164 - the one-equation
//!     subgrid model and its constants (cited, not read)
//!   Fureby, Tabor, Weller & Gosman, *Phys. Fluids* 9 (1997) 1416-1429 - the
//!     model's transport form (cited, not read)
//!   ofgpu `SPEC-LIT.md` §162.4, which states the equations and constants
//!     used, §16 for the filter width and §30.1 for the Werner-Wengle wall
//!     model
//! No GPL-licensed source was consulted.
//!
//! ```text
//! nu_t = C_k Delta sqrt(k)                                             (162.6)
//! d k/dt + div(phi k) - div((nu + nu_t) grad k)
//!      = G - (2/3) k div u - C_e k^{3/2}/Delta                         (162.7)
//! G    = nu_t P,  P = 2 dev(D):dev(D)   (RasCore's production)
//! ```
//!
//! # Why this is not an arm of [`Les`](crate::models::Les)
//!
//! [`crate::models::les`]'s header puts its five models in one enum because
//! they are algebraic: no state between steps. kEqn transports `k`, so it has
//! a matrix, a solve, a bound and an old time level - exactly what
//! [`RasCore`] already assembles for every RAS model. It is therefore its own
//! type on `RasCore`, built with no RAS wall faces (no `k`-based wall
//! function runs here), while `nu_t`'s wall value is the Werner-Wengle model
//! on whichever faces `nut`'s own patch type asked for one, as for `Les`
//! (SPEC-LIT §30.1).
//!
//! # The discretisation (SPEC-LIT §162.4)
//!
//! * `Su = G`, explicit, with the `nu_t` of the previous `correct_nut`;
//! * `Sp = C_e sqrt(max(k, 0))/Delta`, the implicit Patankar sink;
//! * `SuSp = (2/3) div u`, split by sign (zero on a conservative flux);
//! * diffusivity `nu + nu_t` (`sigma_k = 1`).
//!
//! No buoyancy production: the published model has none, and every LES arm
//! here takes the buoyant force through the resolved momentum equation only
//! (SPEC-LIT §30.2, §162.4).

use crate::device::{DevBuf, Gpu};
use crate::error::{Error, Result};
use crate::field::{GpuScalarField, GpuVectorField};
use crate::field_ops::{advance_time_levels, correct_boundary_conditions};
use crate::field_setup::{NutRoughness, WallFaces};
use crate::fv::{fvm_sp, fvm_su, fvm_susp};
use crate::les::{keqn_k_sources, nut_keqn, DeltaSpec, LesDelta, LesSgsKernels};
use crate::mesh::{GpuMesh, HostMesh};
use crate::models::les::LesCoeffs;
use crate::solver::SolverPerformance;
use crate::turbulence::{
    bound_k, nut_boundary, strain_rate_mag, FlowState, RasCore, TurbulenceControls,
};
use crate::wallfunctions::{WallFunctionCoeffs, WernerWengleData};
use crate::{Scalar, Vec3};

/// kEqn on the device - SPEC-LIT §162.4.
pub struct LesKEqn<'m> {
    /// Built with [`WallFaces::none`]: no RAS wall function runs here.
    core: RasCore<'m>,
    coeffs: LesCoeffs,
    /// The subgrid kinetic energy, transported.
    k: GpuScalarField,
    /// The filter width of SPEC-LIT §16.
    delta: LesDelta,
    /// `[n_cells]` the wall distance and its gradient (van Driest, §16.4),
    /// copied in at construction.
    y: DevBuf<Scalar>,
    grad_y: DevBuf<Vec3>,
    /// Werner-Wengle (SPEC-LIT §30.1) on the faces `nut`'s own patch type
    /// asked for one.
    ww: WernerWengleData,
    /// `[n_cells]` the strain-rate magnitude `sqrt(2 S:S)` of the last step.
    s: DevBuf<Scalar>,
    sgs: LesSgsKernels,
}

impl<'m> LesKEqn<'m> {
    /// `wall_faces.nut` is `nut`'s own patch-type set (from
    /// [`crate::field_setup::les_nut_wall_faces`]), read for the Werner-Wengle
    /// model only; `RasCore` gets [`WallFaces::none`]. `y` and `grad_y` are
    /// copied, as [`crate::models::Les::new`] copies them.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gpu: &Gpu,
        hm: &HostMesh,
        mesh: &'m GpuMesh,
        coeffs: LesCoeffs,
        delta: DeltaSpec,
        ctrl: TurbulenceControls,
        wall: WallFunctionCoeffs,
        wall_faces: &WallFaces,
        y: &DevBuf<Scalar>,
        grad_y: &DevBuf<Vec3>,
    ) -> Result<Self> {
        if hm.n_cells != mesh.n_cells || hm.n_boundary_faces != mesh.n_boundary_faces {
            return Err(Error::Config(format!(
                "LesKEqn::new: the host mesh has ({}, {}) cells/boundary faces and \
                 the device mesh ({}, {})",
                hm.n_cells, hm.n_boundary_faces, mesh.n_cells, mesh.n_boundary_faces
            )));
        }
        for (what, len) in [("y", y.len()), ("grad y", grad_y.len())] {
            if len != mesh.n_cells && mesh.n_cells > 0 {
                return Err(Error::Config(format!(
                    "LesKEqn::new: `{what}` has {len} entries, the mesh has {} cells \
                     (SPEC-LIT 6.6)",
                    mesh.n_cells
                )));
            }
        }
        // SPEC-LIT §162.4 (D6): C_k >= 0; C_e > 0, since C_e = 0 removes the
        // only sink and k grows without bound.
        if !(coeffs.ck >= 0.0) || !coeffs.ck.is_finite() {
            return Err(Error::Config(format!(
                "LES: Ck = {}; a model constant must be finite and non-negative",
                coeffs.ck
            )));
        }
        if !(coeffs.ce > 0.0) || !coeffs.ce.is_finite() {
            return Err(Error::Config(format!(
                "LES: Ce = {}; kEqn's dissipation constant must be finite and positive - \
                 Ce = 0 removes the only sink of k (SPEC-LIT 162.4)",
                coeffs.ce
            )));
        }

        let none = WallFaces::none(hm.n_boundary_faces);
        let core = RasCore::new(
            gpu,
            hm,
            mesh,
            ctrl,
            wall,
            &none,
            &NutRoughness::none(hm.n_boundary_faces),
        )?;
        let nc = mesh.n_cells.max(1);
        let mut y_own: DevBuf<Scalar> = gpu.zeros(nc)?;
        let mut gy_own: DevBuf<Vec3> = gpu.zeros(nc)?;
        crate::field_ops::copy_field(gpu, &core.fld, &mut y_own, y, mesh.n_cells)?;
        crate::field_ops::copy_field_vector(gpu, &core.fld, &mut gy_own, grad_y, mesh.n_cells)?;

        Ok(Self {
            core,
            coeffs,
            k: GpuScalarField::zeros(gpu, mesh, "k")?,
            delta: LesDelta::new(gpu, mesh, delta)?,
            y: y_own,
            grad_y: gy_own,
            ww: WernerWengleData::build(gpu, &wall_faces.nut)?,
            s: gpu.zeros(nc)?,
            sgs: LesSgsKernels::new(gpu)?,
        })
    }

    // ---- accessors --------------------------------------------------------

    pub fn k(&self) -> &GpuScalarField {
        &self.k
    }
    pub fn k_mut(&mut self) -> &mut GpuScalarField {
        &mut self.k
    }
    pub fn nut(&self) -> &GpuScalarField {
        &self.core.nut
    }
    pub fn nut_mut(&mut self) -> &mut GpuScalarField {
        &mut self.core.nut
    }
    /// Both written fields at once, for the writer and restart seams.
    pub fn k_and_nut_mut(&mut self) -> (&mut GpuScalarField, &mut GpuScalarField) {
        (&mut self.k, &mut self.core.nut)
    }
    /// The filter width in force.
    pub fn delta(&self) -> &LesDelta {
        &self.delta
    }
    /// The strain-rate magnitude `sqrt(2 S:S)` of the last step.
    pub fn strain_rate(&self) -> &DevBuf<Scalar> {
        &self.s
    }
    pub fn coeffs(&self) -> &LesCoeffs {
        &self.coeffs
    }

    /// `nu_t = 0` everywhere and nothing to put it back - [`crate::models::Les::freeze_nut`]'s
    /// body, on the core's `nut`.
    pub fn freeze_nut(&mut self, gpu: &Gpu) -> Result<()> {
        self.core.freeze_nut(gpu)
    }

    /// Bound the uploaded `k`, evaluate its boundary, build `grad U`, the
    /// strain rate, the filter width and the first `nu_t`. Call once, after
    /// `k` (and `nut`, if the case has one) is uploaded.
    pub fn initialise(&mut self, gpu: &Gpu, flow: &FlowState) -> Result<()> {
        let n = self.core.mesh.n_cells;
        let ctrl = self.core.ctrl;
        bound_k(gpu, &self.core.turb, &mut self.k.f, ctrl.k_min, n)?;
        correct_boundary_conditions(gpu, &self.core.fld, &mut self.k, self.core.mesh)?;
        self.core.update_flow_derived(gpu, flow)?;
        strain_rate_mag(gpu, &self.core.turb, &mut self.s, &self.core.grad_u, n)?;
        self.delta.update(
            gpu,
            self.core.mesh,
            &self.core.grad_u,
            &self.grad_y,
            &self.core.nut.f,
            &self.y,
            flow.nu,
        )?;
        self.correct_nut(gpu, flow)?;
        self.core.store_k_prev(gpu, &self.k.f)?;
        // SPEC-LIT 105.17: the next `correct` is a first step again.
        self.core.restart_time_steps();
        Ok(())
    }

    /// One time step of (162.7), then `nu_t`. Returns `k`'s performance.
    pub fn correct(&mut self, gpu: &Gpu, flow: &FlowState) -> Result<SolverPerformance> {
        let n = self.core.mesh.n_cells;
        let ctrl = self.core.ctrl;

        self.core.store_k_prev(gpu, &self.k.f)?;
        advance_time_levels(gpu, &self.core.fld, &mut self.k)?;
        self.core.open_time_step(ctrl.delta_t);
        // grad U, G = nu_t P with the PREVIOUS nu_t, and div u.
        self.core.update_flow_derived(gpu, flow)?;
        strain_rate_mag(gpu, &self.core.turb, &mut self.s, &self.core.grad_u, n)?;
        // §16.4 reads the previous step's nu_t, as `Les::correct` does.
        self.delta.update(
            gpu,
            self.core.mesh,
            &self.core.grad_u,
            &self.grad_y,
            &self.core.nut.f,
            &self.y,
            flow.nu,
        )?;

        self.core.assemble_transport(gpu, flow, &self.k, ctrl.k_conv(), 1.0)?;
        keqn_k_sources(
            gpu,
            &self.sgs,
            &mut self.core.sp,
            &mut self.core.susp,
            &self.k.f,
            self.delta.delta(),
            &self.core.div_u,
            self.coeffs.ce,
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
        let k_perf = self.core.solve_equation(gpu, &mut self.k, ctrl.k_relax, &sc, false)?;
        bound_k(gpu, &self.core.turb, &mut self.k.f, ctrl.k_min, n)?;
        correct_boundary_conditions(gpu, &self.core.fld, &mut self.k, self.core.mesh)?;

        self.correct_nut(gpu, flow)?;
        Ok(k_perf)
    }

    /// `nu_t = C_k Delta sqrt(k)` (162.6), capped at `nutMax`, then its
    /// boundary values (zero gradient, and the wall value `nut`'s own patch
    /// type names).
    pub fn correct_nut(&mut self, gpu: &Gpu, flow: &FlowState) -> Result<()> {
        let n = self.core.mesh.n_cells;
        let nut_max = self.core.nut_max(flow.nu);
        nut_keqn(
            gpu,
            &self.sgs,
            &mut self.core.nut.f,
            &self.k.f,
            self.delta.delta(),
            self.coeffs.ck,
            nut_max,
            n,
        )?;
        correct_boundary_conditions(gpu, &self.core.fld, &mut self.core.nut, self.core.mesh)?;
        nut_boundary(gpu, &self.core.turb, &mut self.core.nut, self.core.mesh)?;
        Ok(())
    }

    /// The Werner-Wengle wall pass (SPEC-LIT §30.1), as
    /// [`crate::models::Les::apply_werner_wengle_wall_function`].
    pub fn apply_werner_wengle_wall_function(
        &mut self,
        gpu: &Gpu,
        u: &GpuVectorField,
        nu: Scalar,
    ) -> Result<()> {
        self.ww.update_nut(gpu, &mut self.core.nut.bf, u, self.core.mesh, nu)
    }
}
// ==========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{BcKind, GpuSurfaceScalarField, GpuVectorField};
    use crate::field_ops::{correct_boundary_conditions_vector, FieldKernels};
    use crate::les::DeltaSpec;
    use crate::mesh::{GpuMesh, HostMesh};
    use crate::models::les::{Les, LesCoeffs, LesModel};
    use crate::turbulence::{FlowState, TurbulenceControls};
    use crate::wallfunctions::WallFunctionCoeffs;
    use crate::{Scalar, Vec3};

    fn gpu() -> Option<Gpu> {
        Gpu::new(0).ok()
    }

    /// A unit block of 4³ cells (edge and Delta 0.25), every patch a plain
    /// `patch`: no `empty` pair to bias the Gauss gradient.
    fn plain_box() -> HostMesh {
        use crate::blockgen::{build_mesh, BlockSpec, GradedAxis};
        let ax = || GradedAxis { lo: 0.0, hi: 1.0, n: 4, expansion: 1.0, two_sided: false };
        build_mesh(&BlockSpec {
            x: ax(),
            y: ax(),
            z: ax(),
            patch_type: ["patch", "patch", "patch", "patch", "patch", "patch"].map(String::from),
            ..Default::default()
        })
        .expect("the 4^3 block")
    }

    fn controls(dt: Scalar) -> TurbulenceControls {
        let mut ctrl = TurbulenceControls {
            steady: false,
            delta_t: dt,
            k_relax: 1.0,
            eps_relax: 1.0,
            nut_max_coeff: 1e8,
            ..Default::default()
        };
        // Under single, the house single input setting (1e-6 in at most 100
        // sweeps), not a gate tolerance.
        ctrl.k_solver.tolerance = if cfg!(feature = "single") { 1e-6 } else { 1e-14 };
        if cfg!(feature = "single") {
            ctrl.k_solver.max_iter = 100;
        }
        ctrl.k_solver.rel_tol = 0.0;
        ctrl.k_solver.report_residuals = false;
        ctrl
    }

    /// `U = f(x)` in the cells AND, as `fixedValue`, on every boundary face,
    /// so the Gauss gradient of a linear field is exact.
    fn upload_u(gpu: &Gpu, hm: &HostMesh, mesh: &GpuMesh, f: impl Fn(Vec3) -> Vec3) -> Result<GpuVectorField> {
        let fld = FieldKernels::new(gpu)?;
        let mut u = GpuVectorField::zeros(gpu, mesh, "U")?;
        gpu.write(&mut u.f, &hm.c[..hm.n_cells].iter().map(|c| f(*c)).collect::<Vec<_>>())?;
        let n_bf = hm.n_boundary_faces;
        let mut kind = gpu.download(&u.bc_kind)?;
        for v in kind.iter_mut() {
            *v = BcKind::FixedValue as crate::Label;
        }
        gpu.write(&mut u.bc_kind, &kind)?;
        gpu.write(&mut u.fr, &vec![1.0 as Scalar; n_bf])?;
        gpu.write(&mut u.ref_value, &hm.b_cf[..n_bf].iter().map(|c| f(*c)).collect::<Vec<_>>())?;
        correct_boundary_conditions_vector(gpu, &fld, &mut u, mesh)?;
        Ok(u)
    }

    fn model<'m>(gpu: &Gpu, hm: &HostMesh, mesh: &'m GpuMesh, dt: Scalar) -> Result<LesKEqn<'m>> {
        let no_walls = crate::field_setup::WallFaces::none(hm.n_boundary_faces);
        let y = gpu.upload(&vec![crate::walldistance::NO_WALL; mesh.n_cells])?;
        let grad_y = gpu.upload(&vec![Vec3::ZERO; mesh.n_cells])?;
        LesKEqn::new(
            gpu,
            hm,
            mesh,
            LesCoeffs::default(),
            DeltaSpec::default(),
            controls(dt),
            WallFunctionCoeffs::default(),
            &no_walls,
            &y,
            &grad_y,
        )
    }

    /// T-B1: the two constants, and the homogeneous-shear equilibrium
    /// `C_s,eq = C_k^{3/4}/C_e^{1/4}` against this solver's Lilly `C_s`
    /// (SPEC-LIT 162.4).
    #[test]
    fn keqn_constants_reproduce_the_smagorinsky_constant() {
        let c = LesCoeffs::default();
        assert_eq!(c.ck, 0.094 as Scalar);
        assert_eq!(c.ce, 1.048 as Scalar);
        let (ck, ce, cs) = (f64::from(c.ck), f64::from(c.ce), f64::from(c.cs));
        let cs_eq = ck.powf(0.75) / ce.powf(0.25);
        let r = (cs_eq - cs).abs() / cs;
        println!("T-B1: C_s,eq = {cs_eq:.6}, C_s = {cs}, rel {r:.4e}");
        assert!(r <= 0.01, "C_s,eq {cs_eq} against C_s {cs}");
    }

    /// Run the decay of T-B3 for `steps` Euler steps to `t_end`; every cell.
    fn decay(gpu: &Gpu, hm: &HostMesh, mesh: &GpuMesh, steps: usize, t_end: f64) -> Result<Vec<Scalar>> {
        let dt = (t_end / steps as f64) as Scalar;
        let u = GpuVectorField::zeros(gpu, mesh, "U")?;
        let phi = GpuSurfaceScalarField::zeros(gpu, mesh, "phi")?;
        let flow = FlowState::new(&u, &phi, 1e-3);
        let mut m = model(gpu, hm, mesh, dt)?;
        gpu.write(&mut m.k_mut().f, &vec![1.0 as Scalar; hm.n_cells])?;
        m.initialise(gpu, &flow)?;
        for _ in 0..steps {
            m.correct(gpu, &flow)?;
        }
        gpu.sync()?;
        gpu.download(&m.k().f)
    }

    /// T-B3: with `U = 0` the model is `dk/dt = -C_e k^{3/2}/Delta`, whose
    /// solution is `k = (k0^{-1/2} + C_e t/(2 Delta))^{-2}`; the implicit
    /// Patankar sink under Euler converges to it at first order.
    #[test]
    fn decaying_subgrid_energy_follows_the_exact_solution_at_first_order() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };
        let hm = plain_box();
        let mesh = GpuMesh::upload(&gpu, &hm)?;
        let (delta, t_end) = (0.25_f64, 2.4_f64);
        let ce = f64::from(LesCoeffs::default().ce);
        let exact = (1.0 + ce * t_end / (2.0 * delta)).powi(-2);
        let mut err = Vec::new();
        for steps in [1000usize, 2000] {
            let k = decay(&gpu, &hm, &mesh, steps, t_end)?;
            let k0 = f64::from(k[0]);
            for (i, &v) in k.iter().enumerate() {
                assert!(
                    (f64::from(v) - k0).abs() <= crate::precision::roundoff_tol(1e-12) * k0,
                    "{steps} steps: cell {i} k = {v}, cell 0 {k0}"
                );
            }
            let e = (k0 / exact - 1.0).abs();
            println!("T-B3: {steps} steps, k = {k0:.8e}, exact {exact:.8e}, |k/k_exact - 1| = {e:.4e}");
            err.push(e);
        }
        let order = (err[0] / err[1]).log2();
        println!("T-B3: observed order log2(e_1000/e_2000) = {order:.5}");
        assert!(err[1] <= 0.01, "2000 steps: |k/k_exact - 1| = {:e}", err[1]);
        assert!((0.9..=1.1).contains(&order), "observed order {order}");
        Ok(())
    }

    /// T-B4: in a homogeneous shear `U = (S y, 0, 0)` the model settles at
    /// `k* = (C_k/C_e) Delta² S²`, where `nu_t` is Smagorinsky's with
    /// `C_s = C_k^{3/4}/C_e^{1/4}`; on the way it follows the Riccati
    /// solution in `s = sqrt(k)`.
    #[test]
    fn homogeneous_shear_equilibrium_is_smagorinsky() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };
        let hm = plain_box();
        let mesh = GpuMesh::upload(&gpu, &hm)?;
        let (shear, delta, k0, dt, steps) = (10.0_f64, 0.25_f64, 1e-4_f64, 0.002_f64, 3000usize);
        let co = LesCoeffs::default();
        let (ck, ce) = (f64::from(co.ck), f64::from(co.ce));
        let u = upload_u(&gpu, &hm, &mesh, |c| Vec3::new(shear as Scalar * c.y, 0.0, 0.0))?;
        let phi = GpuSurfaceScalarField::zeros(&gpu, &mesh, "phi")?;
        let flow = FlowState::new(&u, &phi, 1e-3);

        let mut m = model(&gpu, &hm, &mesh, dt as Scalar)?;
        gpu.write(&mut m.k_mut().f, &vec![k0 as Scalar; hm.n_cells])?;
        m.initialise(&gpu, &flow)?;
        let (a, b) = (ck * delta * shear * shear / 2.0, ce / (2.0 * delta));
        let s_star = (a / b).sqrt();
        let mut k_mid = 0.0_f64;
        for step in 1..=steps {
            m.correct(&gpu, &flow)?;
            if step == 500 {
                gpu.sync()?;
                k_mid = f64::from(gpu.download(&m.k().f)?[0]);
            }
        }
        gpu.sync()?;
        let k = gpu.download(&m.k().f)?;
        let nut = gpu.download(&m.nut().f)?;

        let t_mid = 500.0 * dt;
        let s_mid = s_star * ((a * b).sqrt() * t_mid + (k0.sqrt() / s_star).atanh()).tanh();
        let r_mid = (k_mid / (s_mid * s_mid) - 1.0).abs();
        println!("T-B4: t = {t_mid} s, k = {k_mid:.8e}, Riccati {:.8e}, rel {r_mid:.4e}", s_mid * s_mid);

        let cs_eq = (ck.powf(0.75) / ce.powf(0.25)) as Scalar;
        let mut smag = Les::new(
            &gpu,
            &hm,
            &mesh,
            LesModel::Smagorinsky,
            LesCoeffs { cs: cs_eq, ..LesCoeffs::default() },
            DeltaSpec::default(),
            controls(dt as Scalar),
            &crate::field_setup::WallFaces::none(hm.n_boundary_faces),
            &gpu.upload(&vec![crate::walldistance::NO_WALL; mesh.n_cells])?,
            &gpu.upload(&vec![Vec3::ZERO; mesh.n_cells])?,
        )?;
        smag.correct(&gpu, &flow)?;
        gpu.sync()?;
        let nut_smag = gpu.download(&smag.nut().f)?;

        let k_star = ck / ce * delta * delta * shear * shear;
        let tol = crate::precision::roundoff_tol(1e-6);
        let (mut wk, mut wn, mut missed) = (0.0_f64, 0.0_f64, 0usize);
        for i in 0..hm.n_cells {
            let rk = (f64::from(k[i]) / k_star - 1.0).abs();
            let rn = (f64::from(nut[i]) / f64::from(nut_smag[i]) - 1.0).abs();
            // The single build prints a miss as MISSED with its measured
            // value instead of failing (the house rule); f64 asserts.
            if cfg!(feature = "single") {
                if rk > tol || rn > tol {
                    missed += 1;
                    println!(
                        "T-B4 MISSED cell {i}: k {} against k* {k_star}, rel {rk:.4e}; nu_t {} against \
                         Smagorinsky {}, rel {rn:.4e} (tol {tol:e})",
                        k[i], nut[i], nut_smag[i]
                    );
                }
            } else {
                assert!(rk <= tol, "cell {i}: k {} against k* {k_star}, rel {rk:e}", k[i]);
                assert!(rn <= tol, "cell {i}: nu_t {} against Smagorinsky {}, rel {rn:e}", nut[i], nut_smag[i]);
            }
            wk = wk.max(rk);
            wn = wn.max(rn);
        }
        if missed > 0 {
            println!("T-B4 MISSED in {missed}/{} cells (gate 1)", hm.n_cells);
        }
        println!(
            "T-B4: t = {} s, k* = {k_star:.6}, worst |k/k* - 1| {wk:.3e}, worst |nu_t/nu_smag - 1| {wn:.3e} (tol {tol:e})",
            steps as f64 * dt
        );
        assert!(r_mid <= 0.01, "t = {t_mid}: k {k_mid} against the Riccati {}, rel {r_mid:e}", s_mid * s_mid);
        Ok(())
    }
}
