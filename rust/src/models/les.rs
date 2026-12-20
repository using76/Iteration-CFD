// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! The algebraic subgrid-scale models: the three of SPEC-LIT §6.5, and
//! Vreman's and Sigma (SPEC-LIT §162, T20-TRB-04a).
//!
//! Written from:
//!   Smagorinsky, *Mon. Weather Rev.* 91 (1963) 99-164
//!   Nicoud & Ducros, *Flow Turbul. Combust.* 62 (1999) 183-200 - WALE
//!   Deardorff, *Boundary-Layer Meteorol.* 18 (1980) 495-527, in the algebraic
//!     form used by FDS (NIST, public domain; `Source/velo.f90` and the FDS
//!     Technical Reference Guide, read in a local `reference/fds` clone that
//!     this repository does not carry), which
//!     SPEC-LIT §6.5 names as the reference implementation
//!   Lilly, in *Proc. IBM Sci. Comput. Symp. Environ. Sci.* (1967) - the value
//!     of `C_s` that the inertial-range argument gives, and why the wall-bounded
//!     value is lower
//!   Vreman, *Phys. Fluids* 16 (2004) 3670-3681, and Nicoud, Baya Toda,
//!     Cabrit, Bose & Lee, *Phys. Fluids* 23 (2011) 085106 (Sigma) - cited,
//!     not read; SPEC-LIT §162 states the equations and constants used
//!   ofgpu `SPEC-LIT.md` §6.5 and §162 for the models and §16 for the filter
//!     width they share, which lives in [`crate::les`]
//! No GPL-licensed source was consulted.
//!
//! # Acknowledgement
//!
//! The Deardorff form implemented here - subgrid kinetic energy estimated from
//! a test-filtered velocity, `nu_t = C_D Delta sqrt(k_sgs)` - follows FDS, a
//! work of the United States National Institute of Standards and Technology
//! and in the public domain. It is used with thanks. The unstructured-mesh
//! test filter that feeds it is ours; `cuda/les.cu` says exactly what was
//! adapted and what was derived.
//!
//! # Why these three are one type and the RAS models are not
//!
//! `src/models/mod.rs` explains why `KEpsilon` and `KOmega` share no trait:
//! one carries `epsilon` and the other `omega`, and a common accessor would
//! mean two different things. That argument does not apply here. All three of
//! these are **algebraic**: they solve no transport equation, they carry no
//! state between steps, and they differ only in the expression that turns
//! `grad U` and `Delta` into `nu_t`. So they are one type and an enum, and the
//! enum is switched on once per time step - outside every kernel launch.
//!
//! # What an LES `correct` does, and what it does not
//!
//! ```text
//! grad U        ->  the strain rate, and WALE's gd = g.g
//! Delta         ->  §16, rebuilt if van Driest damping is on
//! nu_t          ->  one kernel, chosen by the enum
//! boundary      ->  zero-gradient, then any wall function nut's own patch
//!                   type asked for (SPEC-LIT §15.5)
//! ```
//!
//! There is no matrix, no linear solve and no bounding, because there is
//! nothing to bound: every one of the three expressions is non-negative by
//! construction. What there is instead is `nut_max`, the same *DESIGN* ceiling
//! §6.1 puts on the RAS models, because a filter width that has just been
//! smoothed across a mesh jump can otherwise hand the momentum equation a
//! viscosity the time step cannot carry.

use crate::device::{DevBuf, Gpu};
use crate::error::{Error, Result};
use crate::field::{GpuScalarField, GpuVectorField};
use crate::field_ops::{correct_boundary_conditions, FieldKernels};
use crate::fv::{fvc_grad_vector, FvKernels};
use crate::les::{
    nut_deardorff, nut_sigma, nut_smagorinsky, nut_vreman, nut_wale, test_filter, DeltaSpec,
    LesDelta, LesKernels, LesSgsKernels,
};
use crate::mesh::{GpuMesh, HostMesh};
use crate::turbulence::{nut_boundary, strain_rate_mag, FlowState, TurbKernels, TurbulenceControls};
use crate::wallfunctions::WernerWengleData;
use crate::{Scalar, Tensor, Vec3};

/// Which subgrid model - SPEC-LIT §6.5.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LesModel {
    /// `nu_t = (C_s Delta)² sqrt(2 S:S)` - Smagorinsky (1963).
    Smagorinsky,
    /// Nicoud & Ducros (1999). Recovers the `y³` near-wall scaling with no
    /// damping function, which is its reason for existing.
    Wale,
    /// Deardorff (1980), in FDS's algebraic form.
    Deardorff,
    /// Vreman (2004): `nu_t = c Delta² sqrt(B/aa)`, zero in a pure shear and
    /// O(y) at a no-slip wall - SPEC-LIT §162.1.
    Vreman,
    /// Nicoud et al. (2011): `nu_t = (C_sigma Delta)² D` from the singular
    /// values of `grad U`, O(y³) at a no-slip wall - SPEC-LIT §162.2.
    Sigma,
    /// kEqn (Yoshizawa 1986): `nu_t = C_k Delta sqrt(k)` with `k` the
    /// TRANSPORTED subgrid energy - SPEC-LIT §162.4. Not built by [`Les`]:
    /// it carries state between steps, so it is
    /// [`crate::models::LesKEqn`], and `Les::new` refuses it.
    KEqn,
}

impl LesModel {
    /// The name a case writes in `LES { model ...; }`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Smagorinsky => "Smagorinsky",
            Self::Wale => "WALE",
            Self::Deardorff => "Deardorff",
            Self::Vreman => "Vreman",
            Self::Sigma => "Sigma",
            Self::KEqn => "kEqn",
        }
    }

    /// Whether this model needs a near-wall damping function to get the
    /// near-wall limit right.
    ///
    /// Smagorinsky does: its `nu_t` goes like `y⁰` where the true subgrid
    /// stress goes like `y³`, which is what van Driest damping (§16.4) is for.
    /// WALE does not, by construction. Deardorff's estimate inherits whatever
    /// the resolved velocity difference does, which vanishes at a wall because
    /// the velocity does. Vreman's goes like `y` and Sigma's like `y³`
    /// (SPEC-LIT §162.3), so neither asks; nor does kEqn, whose `nu_t` goes
    /// like `y` with `k = 0` at the wall (SPEC-LIT §162.4). Reported rather
    /// than enforced, so a driver can say
    /// so in its log instead of a user finding out from a profile.
    pub fn wants_van_driest(self) -> bool {
        matches!(self, Self::Smagorinsky)
    }
}

/// The one coefficient each model carries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LesCoeffs {
    /// Smagorinsky's `C_s`. SPEC-LIT §6.5 gives the range 0.1-0.2; Lilly's
    /// inertial-range argument gives 0.17, and the value that works in a
    /// wall-bounded flow is nearer 0.1 because the model has no idea a wall is
    /// there. **We default to 0.168**, the inertial-range value, because it is
    /// the one that follows from a derivation rather than from a fit - and
    /// because the near-wall deficiency it exposes is the one van Driest
    /// damping is there to repair. A case that runs Smagorinsky without
    /// damping in a channel should lower it, and the number is a dictionary
    /// entry so that it can.
    pub cs: Scalar,
    /// WALE's `C_w`, 0.325 - Nicoud & Ducros (1999), SPEC-LIT §6.5.
    pub cw: Scalar,
    /// Deardorff's `C_D`, 0.1 - the value FDS uses (`C_DEARDORFF`).
    pub cd: Scalar,
    /// Vreman's `c`, 0.07 (case key `Cv`) - Vreman (2004)'s `c ≈ 2.5 C_s²`,
    /// 0.0706 at this solver's `C_s` 0.168; SPEC-LIT §162.1.
    pub cv: Scalar,
    /// Sigma's `C_sigma`, 1.35 (case key `Csigma`) - Nicoud et al. (2011);
    /// SPEC-LIT §162.2.
    pub csigma: Scalar,
    /// kEqn's `C_k`, 0.094 (case key `Ck`, also Deardorff's alias, read into
    /// [`Self::cd`] there) - Yoshizawa (1986) as the one-equation literature
    /// carries it; SPEC-LIT §162.4.
    pub ck: Scalar,
    /// kEqn's `C_e`, 1.048 (case key `Ce`) - the same source; SPEC-LIT §162.4.
    pub ce: Scalar,
}

impl Default for LesCoeffs {
    fn default() -> Self {
        Self {
            cs: 0.168,
            cw: 0.325,
            cd: 0.1,
            cv: 0.07,
            csigma: 1.35,
            ck: 0.094,
            ce: 1.048,
        }
    }
}

// ==========================================================================
//  The model
// ==========================================================================

/// A large-eddy simulation closure, resident on the device.
pub struct Les<'m> {
    mesh: &'m GpuMesh,
    ctrl: TurbulenceControls,

    model: LesModel,
    coeffs: LesCoeffs,

    fv: FvKernels,
    fld: FieldKernels,
    turb: TurbKernels,
    /// `cuda/les.cu`'s entry points. [`LesDelta`] resolved its own copy for
    /// the filter-width kernels; this one is here so that a `nu_t` pass can
    /// borrow the kernels and the field it writes at the same time, which a
    /// reach-through accessor on `delta` would not allow.
    les: LesKernels,
    /// `cuda/les_sgs.cu`'s entry points (SPEC-LIT §162) - `Some` only for
    /// Vreman and Sigma, so an existing model's construction loads nothing
    /// new.
    sgs: Option<LesSgsKernels>,

    /// The Werner-Wengle LES wall model of SPEC-LIT §30.1, on whichever faces
    /// `nut`'s OWN patch type asked for one and nothing else's (SPEC-LIT
    /// §15.5) - `wall_faces.nut` populated by
    /// [`crate::field_setup::les_nut_wall_faces`], not by the RAS
    /// [`crate::field_setup::nut_wall_faces`] this struct used to read
    /// through the RAS [`crate::wallfunctions::WallData`]: an LES has no `k`
    /// for `nutk`/`nutU` to read and no Newton solve worth running when the
    /// cell-average velocity inverts the wall shear directly.
    ww: WernerWengleData,

    /// The filter width of SPEC-LIT §16, and everything it needs.
    delta: LesDelta,

    nut: GpuScalarField,

    /// `[n_cells]` the wall distance, and its gradient - the wall normal
    /// §16.4 uses. Copied in at construction; both are `NO_WALL`/zero in a
    /// domain with no wall, which is what makes van Driest damping inert
    /// there.
    y: DevBuf<Scalar>,
    grad_y: DevBuf<Vec3>,

    /// `[n_cells]` scratch: `grad U`, the strain-rate magnitude, the
    /// test-filtered velocity and the subgrid kinetic energy.
    grad_u: DevBuf<Tensor>,
    s: DevBuf<Scalar>,
    u_hat: DevBuf<Vec3>,
    k_sgs: DevBuf<Scalar>,
}

impl<'m> Les<'m> {
    /// `y` and `grad_y` come from [`crate::walldistance::wall_distance`] and
    /// are copied, not borrowed. Both are needed only by van Driest damping;
    /// a spec without it never reads them, and a wall-free domain's `NO_WALL`
    /// and zero gradient are the right values for it anyway.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gpu: &Gpu,
        hm: &HostMesh,
        mesh: &'m GpuMesh,
        model: LesModel,
        coeffs: LesCoeffs,
        delta: DeltaSpec,
        ctrl: TurbulenceControls,
        wall_faces: &crate::field_setup::WallFaces,
        y: &DevBuf<Scalar>,
        grad_y: &DevBuf<Vec3>,
    ) -> Result<Self> {
        if model == LesModel::KEqn {
            return Err(Self::keqn_is_not_les());
        }
        if hm.n_cells != mesh.n_cells || hm.n_boundary_faces != mesh.n_boundary_faces {
            return Err(Error::Config(format!(
                "Les::new: the host mesh has ({}, {}) cells/boundary faces and \
                 the device mesh ({}, {})",
                hm.n_cells, hm.n_boundary_faces, mesh.n_cells, mesh.n_boundary_faces
            )));
        }
        for (what, len) in [("y", y.len()), ("grad y", grad_y.len())] {
            if len != mesh.n_cells && mesh.n_cells > 0 {
                return Err(Error::Config(format!(
                    "Les::new: `{what}` has {len} entries, the mesh has {} cells \
                     (SPEC-LIT 6.6)",
                    mesh.n_cells
                )));
            }
        }
        for (name, v) in [
            ("Cs", coeffs.cs),
            ("Cw", coeffs.cw),
            ("Cd", coeffs.cd),
            ("Cv", coeffs.cv),
            ("Csigma", coeffs.csigma),
        ] {
            if !(v >= 0.0) || !v.is_finite() {
                return Err(Error::Config(format!(
                    "LES: {name} = {v}; a model constant must be finite and \
                     non-negative"
                )));
            }
        }

        let nc = mesh.n_cells.max(1);
        let fld = FieldKernels::new(gpu)?;

        let mut y_own: DevBuf<Scalar> = gpu.zeros(nc)?;
        let mut gy_own: DevBuf<Vec3> = gpu.zeros(nc)?;
        crate::field_ops::copy_field(gpu, &fld, &mut y_own, y, mesh.n_cells)?;
        crate::field_ops::copy_field_vector(gpu, &fld, &mut gy_own, grad_y, mesh.n_cells)?;

        Ok(Self {
            mesh,
            ctrl,
            model,
            coeffs,

            fv: FvKernels::new(gpu)?,
            fld,
            turb: TurbKernels::new(gpu)?,
            les: LesKernels::new(gpu)?,
            sgs: match model {
                LesModel::Vreman | LesModel::Sigma => Some(LesSgsKernels::new(gpu)?),
                LesModel::Smagorinsky | LesModel::Wale | LesModel::Deardorff | LesModel::KEqn => None,
            },

            // `wall_faces.nut` is `nut`'s OWN patch type test - SPEC-LIT
            // §30.1/§15.5 - populated by `les_nut_wall_faces`, which reads
            // `wernerWengleWallFunction` and nothing else, so a plain
            // `nutkWallFunction` left on an LES case's `nut` file (a RAS
            // leftover) is correctly read as "no LES wall model here" rather
            // than silently routed through the wrong kernel.
            ww: WernerWengleData::build(gpu, &wall_faces.nut)?,
            delta: LesDelta::new(gpu, mesh, delta)?,

            nut: GpuScalarField::zeros(gpu, mesh, "nut")?,

            y: y_own,
            grad_y: gy_own,

            grad_u: gpu.zeros(nc)?,
            s: gpu.zeros(nc)?,
            u_hat: gpu.zeros(nc)?,
            k_sgs: gpu.zeros(nc)?,
        })
    }

    // ---- accessors --------------------------------------------------------

    pub fn model(&self) -> LesModel {
        self.model
    }
    pub fn coeffs(&self) -> &LesCoeffs {
        &self.coeffs
    }
    pub fn nut(&self) -> &GpuScalarField {
        &self.nut
    }
    pub fn nut_mut(&mut self) -> &mut GpuScalarField {
        &mut self.nut
    }
    /// The filter width in force, and everything §16 computed on the way to
    /// it.
    pub fn delta(&self) -> &LesDelta {
        &self.delta
    }
    /// The subgrid kinetic energy. Deardorff's own estimate when that is the
    /// model; for the other two it is left at zero, because neither has one
    /// and inventing one would be a number a user could plot and believe.
    pub fn k_sgs(&self) -> &DevBuf<Scalar> {
        &self.k_sgs
    }
    /// The strain-rate magnitude `sqrt(2 S:S)` of the last `correct`.
    pub fn strain_rate(&self) -> &DevBuf<Scalar> {
        &self.s
    }

    /// The eddy-viscosity ceiling of SPEC-LIT §6.1's *DESIGN* note, applied
    /// here for the reason given in the module header.
    #[inline]
    pub fn nut_max(&self, nu: Scalar) -> Scalar {
        self.ctrl.nut_max_coeff * nu
    }

    /// `nu_t = 0` everywhere, and the boundary triple rewritten so nothing can
    /// put it back - what `simulationType laminar;` means for an LES case, and
    /// what a DNS on a resolved mesh wants.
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

    // ---- one step ---------------------------------------------------------

    /// Rebuild `nu_t` from the current velocity field.
    ///
    /// One call per time step. There is no outer iteration to converge and no
    /// old time level to rotate: an algebraic model has no memory.
    pub fn correct(&mut self, gpu: &Gpu, flow: &FlowState) -> Result<()> {
        let n = self.mesh.n_cells;
        if n == 0 {
            return Ok(());
        }
        let nut_max = self.nut_max(flow.nu);

        fvc_grad_vector(gpu, &self.fv, &mut self.grad_u, flow.u, self.mesh)?;
        strain_rate_mag(gpu, &self.turb, &mut self.s, &self.grad_u, n)?;

        // §16.4 reads the PREVIOUS step's nu_t, which is the ordinary
        // segregated lag and is what makes u_tau the total shear velocity
        // rather than the molecular one. A spec with no van Driest term
        // returns immediately.
        self.delta.update(
            gpu,
            self.mesh,
            &self.grad_u,
            &self.grad_y,
            &self.nut.f,
            &self.y,
            flow.nu,
        )?;

        match self.model {
            LesModel::Smagorinsky => nut_smagorinsky(
                gpu,
                &self.les,
                &mut self.nut.f,
                &self.s,
                self.delta.delta(),
                self.coeffs.cs,
                nut_max,
                n,
            )?,
            LesModel::Wale => nut_wale(
                gpu,
                &self.les,
                &mut self.nut.f,
                &self.grad_u,
                self.delta.delta(),
                self.coeffs.cw,
                nut_max,
                n,
            )?,
            LesModel::Deardorff => {
                test_filter(
                    gpu,
                    &self.les,
                    &mut self.u_hat,
                    &flow.u.f,
                    &flow.u.bf,
                    self.mesh,
                )?;
                nut_deardorff(
                    gpu,
                    &self.les,
                    &mut self.nut.f,
                    &mut self.k_sgs,
                    &flow.u.f,
                    &self.u_hat,
                    self.delta.delta(),
                    self.coeffs.cd,
                    nut_max,
                    n,
                )?;
            }
            LesModel::Vreman => nut_vreman(
                gpu,
                self.sgs.as_ref().ok_or_else(Self::no_sgs)?,
                &mut self.nut.f,
                &self.grad_u,
                self.delta.delta(),
                self.coeffs.cv,
                nut_max,
                n,
            )?,
            LesModel::Sigma => nut_sigma(
                gpu,
                self.sgs.as_ref().ok_or_else(Self::no_sgs)?,
                &mut self.nut.f,
                &self.grad_u,
                self.delta.delta(),
                self.coeffs.csigma,
                nut_max,
                n,
            )?,
            LesModel::KEqn => return Err(Self::keqn_is_not_les()),
        }

        // Zero-gradient everywhere the model owns the face, then the wall
        // function on the faces `nut`'s OWN patch type asked for - SPEC-LIT
        // §15.5. An LES on a resolved mesh names none of them and this is a
        // no-op, which is the point: it is the case file that decides, not the
        // model.
        correct_boundary_conditions(gpu, &self.fld, &mut self.nut, self.mesh)?;
        nut_boundary(gpu, &self.turb, &mut self.nut, self.mesh)?;

        Ok(())
    }

    /// kEqn reaching `Les`: an internal error, since `build_coupled` builds
    /// [`crate::models::LesKEqn`] for it (SPEC-LIT §162.4).
    fn keqn_is_not_les() -> Error {
        Error::Config(
            "Les: kEqn transports k and is built by LesKEqn, not Les - an \
             internal error in build_coupled, not a setting a case file can fix"
                .to_string(),
        )
    }

    /// A Vreman or Sigma `Les` without `cuda/les_sgs.cu`'s kernels: an
    /// internal error, since [`Self::new`] resolves them for exactly those
    /// two models.
    fn no_sgs() -> Error {
        Error::Config(
            "Les::correct: a Vreman or Sigma model has no les_sgs kernels - an \
             internal error in Les::new, not a setting a case file can fix"
                .to_string(),
        )
    }

    /// The Werner-Wengle wall-function pass (SPEC-LIT §30.1), for a driver
    /// that runs one.
    ///
    /// Separate from [`Self::correct`] for the same reason
    /// [`crate::models::KEpsilon`]'s own wall-function pass is: it needs `U`
    /// with its boundary values already evaluated, which is a driver-level
    /// concern `correct` has no opinion about. No `k` argument - unlike the
    /// RAS wall functions, Werner-Wengle is fed by the wall-parallel
    /// CELL-AVERAGE velocity alone. A driver whose case names no LES wall
    /// model simply never calls this, and the wall faces keep the
    /// zero-gradient value `correct` left.
    pub fn apply_werner_wengle_wall_function(
        &mut self,
        gpu: &Gpu,
        u: &GpuVectorField,
        nu: Scalar,
    ) -> Result<()> {
        self.ww.update_nut(gpu, &mut self.nut.bf, u, self.mesh, nu)
    }

    /// `tau_w` from the last [`Self::apply_werner_wengle_wall_function`]
    /// call, indexed by boundary face - what a driver reads to feed the
    /// thermal wall function's `u_tau = sqrt(tau_w)` substitution (SPEC-LIT
    /// §30.1), via
    /// [`crate::wallfunctions::ThermalWallData::update_from_tau_w`]. Zero
    /// everywhere before the first such call, and on every face this wall
    /// model does not own.
    pub fn tau_w(&self) -> &DevBuf<Scalar> {
        &self.ww.tau_w
    }
}

// ==========================================================================
//  Tests
// ==========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{BcKind, GpuSurfaceScalarField, GpuVectorField};
    use crate::field_ops::correct_boundary_conditions_vector;
    use crate::les::{BaseDelta, SmoothSpec};
    use crate::mesh::PatchKind;
    use crate::wallfunctions::{nut_wall_werner_wengle, tau_w_werner_wengle};
    use crate::Label;

    fn gpu() -> Option<Gpu> {
        Gpu::new(0).ok()
    }

    /// A closed two-dimensional box: `nz = 1`, so the `empty` patches
    /// `box_mesh` puts on `zmin`/`zmax` describe a real 2-D case and every
    /// surface integral closes. On a mesh several cells deep with `empty` ends
    /// the Green-Gauss gradient of a uniform field is not zero, and every
    /// closed-form check below would be measuring the mesh instead of the
    /// model.
    fn flat_box(n: usize, h: Scalar) -> HostMesh {
        let (mut m, points, faces) =
            crate::mesh::topology::tests::box_mesh([n, n, 1], Vec3::new(h, h, h));
        m.compute_geometry(&points, &faces).expect("geometry");
        m.build_cell_face_maps();
        m
    }

    /// A velocity field with EXACT Dirichlet boundary values.
    ///
    /// Green-Gauss reproduces the gradient of a linear field exactly only if
    /// the face values are exact, so a zero-gradient boundary would put an
    /// O(h) error into the one quantity every test here is measuring. `empty`
    /// faces keep their own condition, which evaluates to the cell value and
    /// is what a direction the mesh does not resolve should contribute.
    fn upload_u(
        gpu: &Gpu,
        hm: &HostMesh,
        mesh: &GpuMesh,
        fld: &FieldKernels,
        f: impl Fn(Vec3) -> Vec3,
    ) -> Result<GpuVectorField> {
        let mut u = GpuVectorField::zeros(gpu, mesh, "U")?;

        let cells: Vec<Vec3> = hm.c.iter().map(|c| f(*c)).collect();
        gpu.write(&mut u.f, &cells)?;

        let n_bf = hm.n_boundary_faces;
        let mut kind = gpu.download(&u.bc_kind)?;
        let mut fr = vec![0.0 as Scalar; n_bf];
        let mut rv = vec![Vec3::ZERO; n_bf];

        for bf in 0..n_bf {
            if hm.b_kind[bf] == PatchKind::Empty as Label {
                continue;
            }
            kind[bf] = BcKind::FixedValue as Label;
            fr[bf] = 1.0;
            rv[bf] = f(hm.b_cf[bf]);
        }

        gpu.write(&mut u.bc_kind, &kind)?;
        gpu.write(&mut u.fr, &fr)?;
        gpu.write(&mut u.ref_value, &rv)?;
        correct_boundary_conditions_vector(gpu, fld, &mut u, mesh)?;

        Ok(u)
    }

    fn controls() -> TurbulenceControls {
        TurbulenceControls {
            steady: false,
            delta_t: 1e-3,
            nut_max_coeff: 1e8,
            ..Default::default()
        }
    }

    /// Build a model on a flat box and correct it once against `f`.
    fn run(
        gpu: &Gpu,
        hm: &HostMesh,
        mesh: &GpuMesh,
        model: LesModel,
        delta: DeltaSpec,
        f: impl Fn(Vec3) -> Vec3,
    ) -> Result<(Vec<Scalar>, Vec<Scalar>, Vec<Scalar>)> {
        let fld = FieldKernels::new(gpu)?;
        let u = upload_u(gpu, hm, mesh, &fld, f)?;
        let phi = GpuSurfaceScalarField::zeros(gpu, mesh, "phi")?;
        let flow = FlowState::new(&u, &phi, 1e-5);

        let no_walls = crate::field_setup::WallFaces::none(hm.n_boundary_faces);
        let y = gpu.upload(&vec![crate::walldistance::NO_WALL; mesh.n_cells])?;
        let grad_y = gpu.upload(&vec![Vec3::ZERO; mesh.n_cells])?;

        let mut les = Les::new(
            gpu,
            hm,
            mesh,
            model,
            LesCoeffs::default(),
            delta,
            controls(),
            &no_walls,
            &y,
            &grad_y,
        )?;

        les.correct(gpu, &flow)?;
        gpu.sync()?;

        Ok((
            gpu.download(&les.nut().f)?,
            gpu.download(les.k_sgs())?,
            gpu.download(les.delta().delta())?,
        ))
    }

    /// The cells with no non-`empty` boundary face - the ones whose seven-point
    /// stencil is complete.
    fn interior(hm: &HostMesh, n: usize) -> Vec<usize> {
        let _ = hm;
        let mut v = Vec::new();
        for j in 1..n - 1 {
            for i in 1..n - 1 {
                v.push(i + n * j);
            }
        }
        v
    }

    // ----------------------------------------------------------------------
    //  Smagorinsky
    // ----------------------------------------------------------------------

    /// `nu_t = (C_s Delta)² sqrt(2 S:S)`, against the closed form.
    ///
    /// `U = (a y, 0, 0)` gives `grad U` with one entry, `dU_x/dy = a`, so
    /// `S:S = a²/2` and the strain-rate magnitude is exactly `a`. On a uniform
    /// box the filter width is the edge, so the whole answer is
    /// `(C_s h)² a` - one number, checkable to round-off in every cell.
    #[test]
    fn smagorinsky_is_the_closed_form_in_a_uniform_shear() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let (n, h): (usize, Scalar) = (5, 0.2);
        let a: Scalar = 3.0;
        let hm = flat_box(n, h);
        let mesh = GpuMesh::upload(&gpu, &hm)?;

        let (nut, _, delta) = run(
            &gpu,
            &hm,
            &mesh,
            LesModel::Smagorinsky,
            DeltaSpec::default(),
            |c| Vec3::new(a * c.y, 0.0, 0.0),
        )?;

        let cs = LesCoeffs::default().cs;
        let want = (cs * h) * (cs * h) * a;

        for c in 0..hm.n_cells {
            assert!(
                ((delta[c] - h).abs() as f64)
                    < crate::precision::roundoff_tol(1e-13) * h as f64,
                "cell {c}: Delta = {}",
                delta[c]
            );
            assert!(
                ((nut[c] - want).abs() as f64)
                    < crate::precision::roundoff_tol(1e-12) * want as f64,
                "cell {c}: nu_t = {}, (Cs h)² a = {want}",
                nut[c]
            );
        }

        Ok(())
    }

    /// And it scales with the square of the filter width, which is the only
    /// thing SPEC-LIT §16 changes about it.
    #[test]
    fn smagorinsky_scales_with_the_square_of_delta() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let (n, h): (usize, Scalar) = (5, 0.2);
        let hm = flat_box(n, h);
        let mesh = GpuMesh::upload(&gpu, &hm)?;

        let plain = DeltaSpec::default();
        let doubled = DeltaSpec {
            delta_coeff: 2.0,
            ..Default::default()
        };

        let (a, _, _) = run(&gpu, &hm, &mesh, LesModel::Smagorinsky, plain, |c| {
            Vec3::new(3.0 * c.y, 0.0, 0.0)
        })?;
        let (b, _, _) = run(&gpu, &hm, &mesh, LesModel::Smagorinsky, doubled, |c| {
            Vec3::new(3.0 * c.y, 0.0, 0.0)
        })?;

        for c in 0..hm.n_cells {
            assert!(
                (b[c] - 4.0 * a[c]).abs() < 1e-12 * b[c].max(1e-30),
                "cell {c}: doubling Delta multiplied nu_t by {}",
                b[c] / a[c]
            );
        }

        Ok(())
    }

    // ----------------------------------------------------------------------
    //  WALE
    // ----------------------------------------------------------------------

    /// WALE gives EXACTLY zero in a pure shear, and that is the property it
    /// exists for.
    ///
    /// With `dU_x/dy` the only non-zero entry, `grad U` is nilpotent:
    /// `(grad U)·(grad U) = 0`, so `Sd = 0` and the numerator vanishes
    /// identically. Smagorinsky, given the same field, returns a positive
    /// eddy viscosity - which is precisely its near-wall failure, and the
    /// second half of this test measures the difference rather than asserting
    /// zero against zero.
    #[test]
    fn wale_vanishes_in_a_pure_shear_where_smagorinsky_does_not() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let (n, h): (usize, Scalar) = (5, 0.2);
        let hm = flat_box(n, h);
        let mesh = GpuMesh::upload(&gpu, &hm)?;
        let shear = |c: Vec3| Vec3::new(4.0 * c.y, 0.0, 0.0);

        let (wale, _, _) = run(&gpu, &hm, &mesh, LesModel::Wale, DeltaSpec::default(), shear)?;
        let (smag, _, _) = run(
            &gpu,
            &hm,
            &mesh,
            LesModel::Smagorinsky,
            DeltaSpec::default(),
            shear,
        )?;

        for c in 0..hm.n_cells {
            assert!(
                wale[c].abs() < 1e-20,
                "cell {c}: WALE returned {} in a pure shear",
                wale[c]
            );
            assert!(
                smag[c] > 1e-4,
                "cell {c}: Smagorinsky returned {}, so the contrast is not real",
                smag[c]
            );
        }

        Ok(())
    }

    /// In a pure strain it must return the expression of Nicoud & Ducros, and
    /// here that is a number this test computes from the tensor algebra
    /// independently of the kernel.
    ///
    /// `U = (a x, -a y, 0)` gives `grad U = diag(a, -a, 0)`, so
    /// `S:S = 2a²`, `gd = diag(a², a², 0)`, `Sd = diag(a²/3, a²/3, -2a²/3)`
    /// and `Sd:Sd = (2/3) a⁴`.
    #[test]
    fn wale_is_the_closed_form_in_a_pure_strain() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let (n, h): (usize, Scalar) = (5, 0.2);
        let a: Scalar = 2.5;
        let hm = flat_box(n, h);
        let mesh = GpuMesh::upload(&gpu, &hm)?;

        let (nut, _, _) = run(&gpu, &hm, &mesh, LesModel::Wale, DeltaSpec::default(), |c| {
            Vec3::new(a * c.x, -a * c.y, 0.0)
        })?;

        let ss = 2.0 * a * a;
        let sdsd = (2.0 / 3.0) * a.powi(4);
        let cw = LesCoeffs::default().cw;
        let want = (cw * h) * (cw * h) * sdsd.powf(1.5) / (ss.powf(2.5) + sdsd.powf(1.25));

        assert!(want > 0.0, "the reference value is {want}");

        for c in 0..hm.n_cells {
            assert!(
                ((nut[c] - want).abs() as f64)
                    < crate::precision::roundoff_tol(1e-11) * want as f64,
                "cell {c}: nu_t = {}, Nicoud & Ducros give {want}",
                nut[c]
            );
        }

        Ok(())
    }

    // ----------------------------------------------------------------------
    //  Deardorff
    // ----------------------------------------------------------------------

    /// The test filter annihilates a linear field, so a resolved shear carries
    /// no subgrid energy at all - which is what makes the estimate an estimate
    /// of the UNRESOLVED motion rather than of the motion.
    ///
    /// Checked on the interior cells only: a cell with a Dirichlet face sees
    /// that face's value at half the spacing of a cell centre, so its stencil
    /// is not symmetric and the cancellation is not exact there.
    #[test]
    // f32 (F32-16): linear-field k_sgs 7e-15 over abs 1e-26 in f32
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn deardorff_sees_no_subgrid_energy_in_a_resolved_linear_field() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let (n, h): (usize, Scalar) = (7, 0.2);
        let hm = flat_box(n, h);
        let mesh = GpuMesh::upload(&gpu, &hm)?;

        let (nut, k_sgs, _) = run(
            &gpu,
            &hm,
            &mesh,
            LesModel::Deardorff,
            DeltaSpec::default(),
            |c| Vec3::new(3.0 * c.y + 2.0 * c.x, -1.5 * c.y, 0.0),
        )?;

        for c in interior(&hm, n) {
            assert!(
                k_sgs[c] < 1e-26,
                "interior cell {c}: k_sgs = {} in a linear field",
                k_sgs[c]
            );
            assert!(nut[c] < 1e-13, "interior cell {c}: nu_t = {}", nut[c]);
        }

        Ok(())
    }

    /// And on a field the mesh cannot resolve it must return the closed form.
    ///
    /// With `U = (a y², 0, 0)` the seven-point filter leaves
    /// `u - u_hat = -a h²/6` in an interior cell - the two `y` neighbours
    /// contribute `2 a h²` of curvature between them, spread over the six
    /// faces and halved by the filter's own weight - so
    /// `k_sgs = (a h²)²/72` and `nu_t = C_D h sqrt(k_sgs)`.
    #[test]
    fn deardorff_is_the_closed_form_on_an_unresolved_field() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let (n, h): (usize, Scalar) = (7, 0.2);
        let a: Scalar = 5.0;
        let hm = flat_box(n, h);
        let mesh = GpuMesh::upload(&gpu, &hm)?;

        let (nut, k_sgs, _) = run(
            &gpu,
            &hm,
            &mesh,
            LesModel::Deardorff,
            DeltaSpec::default(),
            |c| Vec3::new(a * c.y * c.y, 0.0, 0.0),
        )?;

        let want_k = (a * h * h) * (a * h * h) / 72.0;
        let want_nut = LesCoeffs::default().cd * h * want_k.sqrt();

        for c in interior(&hm, n) {
            assert!(
                ((k_sgs[c] - want_k).abs() as f64)
                    < crate::precision::roundoff_tol(1e-11) * want_k as f64,
                "cell {c}: k_sgs = {}, closed form {want_k}",
                k_sgs[c]
            );
            assert!(
                ((nut[c] - want_nut).abs() as f64)
                    < crate::precision::roundoff_tol(1e-11) * want_nut as f64,
                "cell {c}: nu_t = {}, C_D Delta sqrt(k_sgs) = {want_nut}",
                nut[c]
            );
        }

        Ok(())
    }

    // ----------------------------------------------------------------------
    //  The contract
    // ----------------------------------------------------------------------

    /// A uniform flow has no subgrid anything, whichever model is asked.
    #[test]
    // f32 (F32-16): uniform-flow nu_t 7e-10 over abs 1e-15 in f32
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn a_uniform_flow_has_no_eddy_viscosity() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let hm = flat_box(5, 0.2);
        let mesh = GpuMesh::upload(&gpu, &hm)?;

        for model in [LesModel::Smagorinsky, LesModel::Wale, LesModel::Deardorff] {
            let (nut, _, _) = run(&gpu, &hm, &mesh, model, DeltaSpec::default(), |_| {
                Vec3::new(1.7, -0.3, 0.0)
            })?;
            // Not zero to the last bit: the Green-Gauss gradient of a uniform
            // field cancels to round-off rather than identically, so
            // Smagorinsky's sqrt(2 S:S) lands near 1e-15 s^-1 and its nu_t
            // near 1e-18 m²/s. That is fifteen orders below the sheared case
            // in `smagorinsky_is_the_closed_form_in_a_uniform_shear`, which is
            // what "no eddy viscosity" can mean in floating point.
            for (c, &v) in nut.iter().enumerate() {
                assert!(
                    v.abs() < 1e-15,
                    "{}: cell {c} has nu_t = {v} in a uniform flow",
                    model.name()
                );
            }
        }

        Ok(())
    }

    /// The eddy-viscosity ceiling of SPEC-LIT §6.1, applied here for the
    /// reason the module header gives.
    #[test]
    fn nut_is_capped() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let hm = flat_box(4, 0.25);
        let mesh = GpuMesh::upload(&gpu, &hm)?;

        let fld = FieldKernels::new(&gpu)?;
        let u = upload_u(&gpu, &hm, &mesh, &fld, |c| Vec3::new(1e6 * c.y, 0.0, 0.0))?;
        let phi = GpuSurfaceScalarField::zeros(&gpu, &mesh, "phi")?;
        let nu: Scalar = 1e-5;
        let flow = FlowState::new(&u, &phi, nu);

        let no_walls = crate::field_setup::WallFaces::none(hm.n_boundary_faces);
        let y = gpu.upload(&vec![crate::walldistance::NO_WALL; mesh.n_cells])?;
        let grad_y = gpu.upload(&vec![Vec3::ZERO; mesh.n_cells])?;

        let ctrl = TurbulenceControls {
            nut_max_coeff: 1e3,
            ..controls()
        };

        let mut les = Les::new(
            &gpu,
            &hm,
            &mesh,
            LesModel::Smagorinsky,
            LesCoeffs::default(),
            DeltaSpec::default(),
            ctrl,
            &no_walls,
            &y,
            &grad_y,
        )?;
        les.correct(&gpu, &flow)?;
        gpu.sync()?;

        let cap = les.nut_max(nu);
        for (c, &v) in gpu.download(&les.nut().f)?.iter().enumerate() {
            assert!(v <= cap * (1.0 + 1e-12), "cell {c}: nu_t = {v}, cap {cap}");
        }
        assert!(
            gpu.download(&les.nut().f)?[0] >= cap * (1.0 - 1e-12),
            "the cap was never reached, so this measures nothing"
        );

        Ok(())
    }

    /// `simulationType laminar;` on an LES case, and a DNS on a resolved mesh.
    #[test]
    fn freezing_nut_zeroes_it_everywhere() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let hm = flat_box(4, 0.25);
        let mesh = GpuMesh::upload(&gpu, &hm)?;

        let no_walls = crate::field_setup::WallFaces::none(hm.n_boundary_faces);
        let y = gpu.upload(&vec![crate::walldistance::NO_WALL; mesh.n_cells])?;
        let grad_y = gpu.upload(&vec![Vec3::ZERO; mesh.n_cells])?;

        let mut les = Les::new(
            &gpu,
            &hm,
            &mesh,
            LesModel::Smagorinsky,
            LesCoeffs::default(),
            DeltaSpec::default(),
            controls(),
            &no_walls,
            &y,
            &grad_y,
        )?;
        les.freeze_nut(&gpu)?;
        gpu.sync()?;

        for v in gpu.download(&les.nut().f)? {
            assert_eq!(v, 0.0);
        }
        for v in gpu.download(&les.nut().bf)? {
            assert_eq!(v, 0.0);
        }

        Ok(())
    }

    /// Smagorinsky is the model that needs van Driest damping and WALE is not,
    /// and a driver has to be able to say so in its log.
    #[test]
    fn only_smagorinsky_asks_for_van_driest() {
        assert!(LesModel::Smagorinsky.wants_van_driest());
        assert!(!LesModel::Wale.wants_van_driest());
        assert!(!LesModel::Deardorff.wants_van_driest());
    }

    /// The published constants, pinned. `C_w = 0.325` and `C_D = 0.1` are
    /// facts about two papers; `C_s` is a choice and the doc comment on it
    /// says so.
    #[test]
    fn the_model_constants_are_the_published_ones() {
        let c = LesCoeffs::default();
        assert!((c.cw - 0.325).abs() < 1e-15);
        assert!((c.cd - 0.1).abs() < 1e-15);
        assert!((0.1..=0.2).contains(&c.cs), "Cs = {} is outside SPEC-LIT §6.5's range", c.cs);
    }

    // ----------------------------------------------------------------------
    //  Vreman and Sigma - SPEC-LIT §162 (T20-TRB-04a)
    // ----------------------------------------------------------------------

    /// T-A1: the two published constants, and Vreman's c = 2.5 C_s² against
    /// this solver's own Lilly C_s (2.5 * 0.168² = 0.0706).
    #[test]
    fn vreman_and_sigma_constants_and_the_smagorinsky_identity() {
        let c = LesCoeffs::default();
        assert_eq!(c.cv, 0.07 as Scalar);
        assert_eq!(c.csigma, 1.35 as Scalar);
        let cs = f64::from(c.cs);
        let cv = f64::from(c.cv);
        let r = (cv - 2.5 * cs * cs).abs() / cv;
        println!("T-A1: 2.5 Cs² = {:.6}, Cv = {cv}, rel {r:.4e}", 2.5 * cs * cs);
        assert!(r <= 0.01, "Cv {cv} against 2.5 Cs² {}", 2.5 * cs * cs);
    }

    /// The SPEC-LIT 162.2 floor of the closed-form singular values.
    fn sqrt_eps_floor() -> f64 {
        if cfg!(feature = "single") {
            3e-3
        } else {
            1e-6
        }
    }

    /// A unit block of 4³ cells, every patch a plain `patch`.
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

    /// T-A5: through `Les::correct` on uniform gradients, the closed forms
    /// of T-A2 and its zero classes.
    #[test]
    fn vreman_and_sigma_are_the_closed_forms_on_uniform_gradients() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };
        let hm = plain_box();
        let mesh = GpuMesh::upload(&gpu, &hm)?;
        let co = LesCoeffs::default();
        let (cv, cs) = (f64::from(co.cv), f64::from(co.csigma));
        let tol = crate::precision::roundoff_tol(1e-12);
        let floor = sqrt_eps_floor();
        let (s, a_d, a_e) = (4.0, 1.5, 0.7);

        // (row, U, Vreman's closed form / Delta², Sigma's / (C_sigma Delta)²
        // or None for a zero class with its sigma1).
        type Row = (&'static str, fn(Vec3) -> Vec3, f64, Option<f64>, f64);
        let rows: [Row; 5] = [
            ("(a) diag(3,-1,-2)", |c| Vec3::new(3.0 * c.x, -c.y, -2.0 * c.z), (49.0_f64 / 14.0).sqrt(), Some(1.0 / 9.0), 3.0),
            ("(b) pure shear", |c| Vec3::new(4.0 * c.y, 0.0, 0.0), 0.0, None, 4.0),
            ("(c) solid rotation", |c| Vec3::new(-2.0 * c.y, 2.0 * c.x, 0.0), 2.0 / 2.0_f64.sqrt(), None, 2.0),
            ("(d) axisymmetric", |c| Vec3::new(3.0 * c.x, -1.5 * c.y, -1.5 * c.z), a_d * 1.5_f64.sqrt(), None, 2.0 * a_d),
            ("(e) isotropic", |c| Vec3::new(0.7 * c.x, 0.7 * c.y, 0.7 * c.z), a_e, None, a_e),
        ];
        for (row, f, vrem, sig, s1) in rows {
            let (v, _, delta) = run(&gpu, &hm, &mesh, LesModel::Vreman, DeltaSpec::default(), f)?;
            let (g, _, _) = run(&gpu, &hm, &mesh, LesModel::Sigma, DeltaSpec::default(), f)?;
            let (mut wv, mut wg) = (0.0_f64, 0.0_f64);
            for c in 0..hm.n_cells {
                let d = f64::from(delta[c]);
                let (vc, gc) = (f64::from(v[c]), f64::from(g[c]));
                if vrem > 0.0 {
                    let want = cv * d * d * vrem;
                    wv = wv.max((vc - want).abs() / (tol * want));
                } else {
                    wv = wv.max(vc.abs() / (tol * cv * d * d * s));
                }
                if let Some(k) = sig {
                    let want = cs * d * cs * d * k;
                    wg = wg.max((gc - want).abs() / (tol * want));
                } else {
                    wg = wg.max(gc.abs() / (floor * cs * d * cs * d * s1));
                }
            }
            println!("T-A5 {row}: Vreman worst ratio {wv:.3e}, Sigma worst ratio {wg:.3e}");
            assert!(wv <= 1.0, "{row}: Vreman ratio {wv:e}");
            assert!(wg <= 1.0, "{row}: Sigma ratio {wg:e}");
        }
        Ok(())
    }

    /// T-A6: a uniform flow gives the two new models no eddy viscosity, to
    /// the floor the Green-Gauss round-off and SPEC-LIT 162.2 leave.
    #[test]
    fn a_uniform_flow_gives_vreman_and_sigma_no_eddy_viscosity() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };
        let h: Scalar = 0.2;
        let hm = flat_box(5, h);
        let mesh = GpuMesh::upload(&gpu, &hm)?;
        let co = LesCoeffs::default();
        let speed = (1.7_f64 * 1.7 + 0.3 * 0.3).sqrt();
        for (model, c) in [(LesModel::Vreman, f64::from(co.cv)), (LesModel::Sigma, f64::from(co.csigma).powi(2))] {
            let (nut, _, delta) = run(&gpu, &hm, &mesh, model, DeltaSpec::default(), |_| {
                Vec3::new(1.7, -0.3, 0.0)
            })?;
            let mut worst = 0.0_f64;
            for (i, &v) in nut.iter().enumerate() {
                let d = f64::from(delta[i]);
                let bound = sqrt_eps_floor() * c * d * d * speed / f64::from(h);
                worst = worst.max(f64::from(v).abs() / bound);
                assert!(f64::from(v).abs() <= bound, "{}: cell {i} nu_t {v:e}, bound {bound:e}", model.name());
            }
            println!("T-A6 {}: worst nu_t / bound {worst:.3e}", model.name());
        }
        Ok(())
    }

    /// A filter-width description that mentions a stage the spec does not have
    /// would be a lie in the log; this is the cheap end of that check.
    #[test]
    fn a_wrong_length_wall_distance_is_refused() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let hm = flat_box(3, 0.25);
        let mesh = GpuMesh::upload(&gpu, &hm)?;
        let no_walls = crate::field_setup::WallFaces::none(hm.n_boundary_faces);

        let short: DevBuf<Scalar> = gpu.zeros(hm.n_cells - 1)?;
        let grad_y = gpu.upload(&vec![Vec3::ZERO; mesh.n_cells])?;

        assert!(Les::new(
            &gpu,
            &hm,
            &mesh,
            LesModel::Wale,
            LesCoeffs::default(),
            DeltaSpec {
                base: BaseDelta::MaxEdge,
                smooth: Some(SmoothSpec::default()),
                ..Default::default()
            },
            controls(),
            &no_walls,
            &short,
            &grad_y,
        )
        .is_err());

        Ok(())
    }

    // ----------------------------------------------------------------------
    //  Werner-Wengle - SPEC-LIT §30.1
    // ----------------------------------------------------------------------

    /// `wall_faces.nut` reaching `Les` through [`Les::new`] must be exactly
    /// the faces [`Les::apply_werner_wengle_wall_function`] writes on - no
    /// more, no less - and [`Les::tau_w`] must carry the value the same call
    /// computed, ready for a driver's thermal wall function.
    #[test]
    fn werner_wengle_wall_function_writes_nut_and_tau_w_on_its_own_faces() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let (n, h): (usize, Scalar) = (5, 0.2);
        let hm = flat_box(n, h);
        let mesh = GpuMesh::upload(&gpu, &hm)?;

        // `flat_box`'s own wall patch is `ymin` (see `topology::box_mesh`);
        // mark its faces as the LES wall model's own, exactly as
        // `les_nut_wall_faces` would from a `nut` file whose `ymin` entry
        // reads `wernerWengleWallFunction`.
        let p = hm.patches[2].clone();
        assert_eq!(p.name, "ymin");
        let mut wall_faces = crate::field_setup::WallFaces::none(hm.n_boundary_faces);
        for i in 0..p.size {
            wall_faces.nut[p.start + i] = true;
        }

        let nu: Scalar = 1e-5;
        let u_mag: Scalar = 0.5;
        // A UNIFORM cell velocity, left at the wall's own no-slip zero
        // (`GpuVectorField::zeros`'s own boundary value, never overwritten) -
        // Werner-Wengle reads the CELL-AVERAGE speed directly, so this alone
        // is enough to give every `ymin` face a non-zero |u_p|.
        let mut u = GpuVectorField::zeros(&gpu, &mesh, "U")?;
        gpu.write(&mut u.f, &vec![Vec3::new(u_mag, 0.0, 0.0); hm.n_cells])?;
        let phi = GpuSurfaceScalarField::zeros(&gpu, &mesh, "phi")?;
        let flow = FlowState::new(&u, &phi, nu);

        let y = gpu.upload(&vec![crate::walldistance::NO_WALL; mesh.n_cells])?;
        let grad_y = gpu.upload(&vec![Vec3::ZERO; mesh.n_cells])?;

        let mut les = Les::new(
            &gpu,
            &hm,
            &mesh,
            LesModel::Smagorinsky,
            LesCoeffs::default(),
            DeltaSpec::default(),
            controls(),
            &wall_faces,
            &y,
            &grad_y,
        )?;

        les.correct(&gpu, &flow)?;
        les.apply_werner_wengle_wall_function(&gpu, &u, nu)?;
        gpu.sync()?;

        let nut_bf = gpu.download(&les.nut().bf)?;
        let tau_w = gpu.download(les.tau_w())?;

        for i in 0..p.size {
            let bf = p.start + i;
            let want_tau = tau_w_werner_wengle(u_mag, hm.b_y[bf], nu);
            let want_nut = nut_wall_werner_wengle(want_tau, hm.b_y[bf], u_mag, nu);
            assert!(want_tau > 0.0, "test setup: face {bf} has no wall shear to measure");

            assert!(
                (tau_w[bf] - want_tau).abs() <= 1e-9 * want_tau,
                "face {bf}: tau_w = {}, host {want_tau}",
                tau_w[bf]
            );
            assert!(
                (nut_bf[bf] - want_nut).abs() <= 1e-9 * want_nut.max(nu),
                "face {bf}: nu_t,w = {}, host {want_nut}",
                nut_bf[bf]
            );
        }

        // A face this wall model does not own (`xmin`, Generic, never
        // marked) is left exactly where `correct`'s own zero-gradient pass
        // put it, not written by the Werner-Wengle kernel.
        let other = hm.patches[0].start;
        assert_eq!(tau_w[other], 0.0, "an unmarked face must not get a tau_w");

        Ok(())
    }

    // ----------------------------------------------------------------------
    //  Van Driest damping, on a REAL wall distance - SPEC-LIT §16.4/§30.2
    // ----------------------------------------------------------------------

    /// SPEC-LIT §30.2: an LES's van Driest damping must actually ENGAGE when
    /// the case asks for it - not merely fail to crash - and this is checked
    /// against a wall distance the Poisson solve of SPEC-LIT §6.6 actually
    /// produced on a real mesh, not the synthetic `NO_WALL` sentinel every
    /// other test in this module uses (those exist to isolate the algebraic
    /// models from the wall distance entirely; this one exists to prove the
    /// two machineries connect).
    ///
    /// Two identical `Les` models, differing only in `DeltaSpec::van_driest`,
    /// see the SAME sheared flow; the damped one's filter width at the
    /// wall-adjacent cell must come out below the geometric (undamped) one's.
    #[test]
    fn van_driest_damping_actually_engages_on_a_real_mesh() -> Result<()> {
        let Some(gpu) = gpu() else {
            return Ok(());
        };

        let (n, h): (usize, Scalar) = (6, 0.05);
        let hm = flat_box(n, h);
        let mesh = GpuMesh::upload(&gpu, &hm)?;

        let wd = crate::walldistance::wall_distance(
            &gpu,
            &hm,
            &mesh,
            &crate::io::case::SolverControls::default(),
            0,
        )?;
        assert!(wd.n_wall_faces > 0, "test setup: flat_box has no wall faces");

        // A parabolic profile across the wall-normal (y) direction, zero at
        // both `ymin`/`ymax` walls (left at `GpuVectorField::zeros`'s own
        // no-slip boundary value, never overwritten) and maximal at the
        // centre - real shear at the wall, which is what gives van Driest's
        // `u_tau`/`y+` something other than zero to work with.
        let y_extent = n as Scalar * h;
        let yc = y_extent / 2.0;
        let u0: Scalar = 0.5;
        let mut u = GpuVectorField::zeros(&gpu, &mesh, "U")?;
        let u_vals: Vec<Vec3> = hm
            .c
            .iter()
            .map(|c| {
                let r = 1.0 - ((c.y - yc) / yc).powi(2);
                Vec3::new(u0 * r.max(0.0), 0.0, 0.0)
            })
            .collect();
        gpu.write(&mut u.f, &u_vals)?;
        let phi = GpuSurfaceScalarField::zeros(&gpu, &mesh, "phi")?;
        let nu: Scalar = 1e-5;
        let flow = FlowState::new(&u, &phi, nu);

        let no_walls = crate::field_setup::WallFaces::none(hm.n_boundary_faces);

        let mut damped = Les::new(
            &gpu,
            &hm,
            &mesh,
            LesModel::Smagorinsky,
            LesCoeffs::default(),
            DeltaSpec { van_driest: true, ..Default::default() },
            controls(),
            &no_walls,
            &wd.y.f,
            &wd.grad_y,
        )?;
        let mut geometric = Les::new(
            &gpu,
            &hm,
            &mesh,
            LesModel::Smagorinsky,
            LesCoeffs::default(),
            DeltaSpec::default(),
            controls(),
            &no_walls,
            &wd.y.f,
            &wd.grad_y,
        )?;

        damped.correct(&gpu, &flow)?;
        geometric.correct(&gpu, &flow)?;
        gpu.sync()?;

        let damped_delta = gpu.download(damped.delta().delta())?;
        let geometric_delta = gpu.download(geometric.delta().delta())?;
        let y = gpu.download(&wd.y.f)?;

        // The cell with the smallest wall distance is the wall-adjacent one -
        // exactly where the damping should bite hardest.
        let (c, &y_c) = y
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .expect("flat_box has at least one cell");

        assert!(
            damped_delta[c] < geometric_delta[c],
            "cell {c} (y = {y_c}): van Driest delta {} is not below the geometric delta {}",
            damped_delta[c],
            geometric_delta[c]
        );

        Ok(())
    }
}
