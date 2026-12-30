// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! Warm fluid weighs less (SLO-05, SPEC-LIT §20.21): each phase by its own
//! temperature and expansion, on the faces where gravity's force already is, and
//! its work in the energy of §20.17. The liquid's expansion is the case's or its
//! fluid's; the gas's is one over its mean temperature at the start.
//!
//! Written from:
//!   ofgpu SPEC-LIT.md §20.21, (20.21m) to (20.21o); §20.5 for the face force
//!   J. Boussinesq, "Theorie analytique de la chaleur", vol. 2 (1903)
//!
//! Provenance: ORIGINAL. No GPL-licensed source was consulted.

use cudarc::driver::{CudaFunction, PushKernelArg};

use crate::device::{cfg_for, DevBuf, Gpu, KernelSet};
use crate::error::{Error, Result};
use crate::field::{GpuScalarField, GpuSurfaceScalarField, GpuVectorField};
use crate::mesh::GpuMesh;
use crate::solver;
use crate::tank_motion::FrameState;
use crate::vof::VofProperties;
use crate::{DVec3, Label, Scalar, Vec3};

/// `T - T_sat` of the liquid and of the gas.
type Heats = [DevBuf<Scalar>; 2];

/// The row of `vofIlEnergy`'s sums that holds the work.
const WORK: Label = 6;

/// §20.21's buoyancy. Made by [`crate::vof::Vof::enable_buoyancy`] alone.
pub(crate) struct Buoyancy {
    /// 1/K, the liquid's; the gas's follows from the start.
    beta: f64,
    rho: [f64; 2],
    t_sat: f64,
    /// `rho beta` of each phase, kg/(m^3 K), and the `T - T_sat` it weighs
    /// nothing more at: the phase's mean at the start.
    by: [Scalar; 2],
    level: [Scalar; 2],
    flux_k: CudaFunction,
    flux_boundary_k: CudaFunction,
    work_k: CudaFunction,
    /// `rho' (f . Sf)`, of the last body-force update.
    pub flux: GpuSurfaceScalarField,
}

fn frame(s: &FrameState) -> [Vec3; 4] {
    let v = |a: DVec3| Vec3::new(a.x as Scalar, a.y as Scalar, a.z as Scalar);
    [v(s.g_eff), v(s.centre), v(s.omega), v(s.omega_dot)]
}

impl Buoyancy {
    pub(crate) fn new(gpu: &Gpu, m: &GpuMesh, beta: f64, props: &VofProperties, t_sat: Scalar) -> Result<Self> {
        if !(beta.is_finite() && beta >= 0.0) {
            return Err(Error::Config(format!("beta: {beta}; a thermal expansion, 1/K, not below 0 (SPEC-LIT 20.21)")));
        }
        let k = KernelSet::new(gpu, crate::kernels::VOF_BUOYANCY)?;
        Ok(Self {
            beta,
            rho: [props.rho1, props.rho2].map(f64::from),
            t_sat: f64::from(t_sat),
            by: [0.0; 2],
            level: [0.0; 2],
            flux_k: k.func("vofWarmFlux")?,
            flux_boundary_k: k.func("vofWarmFluxBoundary")?,
            work_k: k.func("vofWarmWork")?,
            flux: GpuSurfaceScalarField::zeros(gpu, m, "warmFlux")?,
        })
    }

    /// The levels, from the fields the run starts with; on the host, once.
    pub(crate) fn find_levels(&mut self, gpu: &Gpu, m: &GpuMesh, alpha: &DevBuf<Scalar>, th: &Heats) -> Result<()> {
        let (a, v) = (gpu.download(alpha)?, gpu.download(&m.v)?);
        let mut level = [0.0f64; 2];
        for (k, level) in level.iter_mut().enumerate() {
            let th = gpu.download(&th[k])?;
            let (mut heat, mut room) = (0.0, 0.0);
            for c in 0..m.n_cells {
                let a = f64::from(a[c]);
                let w = f64::from(v[c]) * if k == 0 { a } else { 1.0 - a };
                heat += w * f64::from(th[c]);
                room += w;
            }
            *level = if room > 0.0 { heat / room } else { 0.0 };
        }
        self.set_levels(level);
        Ok(())
    }

    /// The levels of a run that goes on.
    pub(crate) fn set_levels(&mut self, level: [f64; 2]) {
        self.level = level.map(|l| l as Scalar);
        self.by = [self.rho[0] * self.beta, self.rho[1] / (self.t_sat + level[1])].map(|b| b as Scalar);
    }

    pub(crate) fn levels(&self) -> [f64; 2] {
        self.level.map(f64::from)
    }

    /// (20.21m), (20.21n) into [`Self::flux`]; `u` for what its patches hold.
    pub(crate) fn update(
        &mut self,
        gpu: &Gpu,
        m: &GpuMesh,
        alpha: &DevBuf<Scalar>,
        th: &Heats,
        u: &GpuVectorField,
        f: &FrameState,
    ) -> Result<()> {
        let (nif, nbf) = (m.n_internal_faces, m.n_boundary_faces);
        let (il, bl) = (nif as Label, nbf as Label);
        let ([g, c, w, dw], [b1, b2], [l1, l2]) = (frame(f), self.by, self.level);
        unsafe {
            if nif > 0 {
                gpu.stream()
                    .launch_builder(&self.flux_k)
                    .arg(&mut self.flux.f)
                    .arg(alpha)
                    .arg(&th[0])
                    .arg(&th[1])
                    .arg(&m.weights)
                    .arg(&m.sf)
                    .arg(&m.cf)
                    .arg(&m.owner)
                    .arg(&m.neighbour)
                    .arg(&b1)
                    .arg(&b2)
                    .arg(&l1)
                    .arg(&l2)
                    .arg(&g)
                    .arg(&c)
                    .arg(&w)
                    .arg(&dw)
                    .arg(&il)
                    .launch(cfg_for(nif))?;
            }
            if nbf > 0 {
                gpu.stream()
                    .launch_builder(&self.flux_boundary_k)
                    .arg(&mut self.flux.bf)
                    .arg(alpha)
                    .arg(&th[0])
                    .arg(&th[1])
                    .arg(&m.b_weights)
                    .arg(&m.b_sf)
                    .arg(&m.b_cf)
                    .arg(&m.b_face_cells)
                    .arg(&m.b_nbr_cell)
                    .arg(&m.b_kind)
                    .arg(&u.fr)
                    .arg(&u.bc_kind)
                    .arg(&b1)
                    .arg(&b2)
                    .arg(&l1)
                    .arg(&l2)
                    .arg(&g)
                    .arg(&c)
                    .arg(&w)
                    .arg(&dw)
                    .arg(&bl)
                    .launch(cfg_for(nbf))?;
            }
        }
        Ok(())
    }

    /// (20.21o) on what `vofIlEnergy` left in `parts`: the force's work over the
    /// step, from `th` at its start and at its end.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn work(
        &self,
        gpu: &Gpu,
        m: &GpuMesh,
        parts: &mut DevBuf<f64>,
        alpha: &GpuScalarField,
        [th0, th]: [&Heats; 2],
        u: &GpuVectorField,
        f: &FrameState,
        dt: f64,
    ) -> Result<()> {
        let nl = m.n_cells as Label;
        let (cfg, by) = (solver::reduce_geometry(m.n_cells).0, dt / self.rho[0]);
        let ([g, c, w, dw], [b1, b2], [l1, l2]) = (frame(f), self.by, self.level);
        unsafe {
            gpu.stream()
                .launch_builder(&self.work_k)
                .arg(parts)
                .arg(&alpha.f0)
                .arg(&alpha.f)
                .arg(&th0[0])
                .arg(&th0[1])
                .arg(&th[0])
                .arg(&th[1])
                .arg(&u.f0)
                .arg(&u.f)
                .arg(&m.c)
                .arg(&m.v)
                .arg(&by)
                .arg(&b1)
                .arg(&b2)
                .arg(&l1)
                .arg(&l2)
                .arg(&g)
                .arg(&c)
                .arg(&w)
                .arg(&dw)
                .arg(&WORK)
                .arg(&nl)
                .launch(cfg)?;
        }
        Ok(())
    }
}
