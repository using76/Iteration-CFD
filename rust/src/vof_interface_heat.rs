// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! Evaporation and condensation from the heat that reaches the interface
//! (SLO-02, SPEC-LIT §20.16): `phaseChangeModel InterfaceHeat`.
//!
//! A face between a cell of `alpha >= 1/2` and one below conducts from each
//! side to the interface, over the distance to where §20.15's plane cuts the
//! face's line, and the heat that arrives there makes the mass. This module
//! holds the kinetics, the device state with its launches, the ledger (heat
//! used against mass applied and mass still owed) and an f64 host twin of
//! `cuda/vof_interface_heat.cu`. [`crate::vof::Vof`] calls it from §20.8's
//! hook and from the energy solve, for this model alone.
//!
//! Written from:
//!   ofgpu `SPEC-LIT.md` §20.16, which derives every expression here, §20.15
//!     and §20.8
//!   I. Tanasawa, *Adv. Heat Transfer* 21 (1991) 55 - cited, NOT read
//!   O. Kartuzova, M. Kassemi, AIAA SciTech 2024, NTRS 20230017517, eq. (9)
//! No GPL-licensed source was consulted.

use cudarc::driver::{CudaFunction, PushKernelArg};

use crate::device::{cfg_for, DevBuf, Gpu, KernelSet};
use crate::error::Result;
use crate::field::{GpuScalarField, GpuSurfaceScalarField};
use crate::field_ops::{self, FieldKernels};
use crate::fv::{self, FvKernels, GradScheme};
use crate::ldu::GpuLduMatrix;
use crate::mesh::GpuMesh;
use crate::solver::{self, SolverKernels, SolverWorkspace};
use crate::vof::{VofProperties, VofThermal};
use crate::{Label, Scalar, Vec3};

/// The universal gas constant, J/(mol K) (2019 SI, exact to the digits here).
pub const R_GAS: f64 = 8.314_462_618;

/// `InterfaceHeatCoeffs/kinetics`: the resistance of the interface itself.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Kinetics {
    /// None: the interface is at `T_sat`.
    #[default]
    Equilibrium,
    /// Linearised about `T_sat`; `sigma` the accommodation coefficient,
    /// `molar_mass` in kg/mol.
    Tanasawa { sigma: Scalar, molar_mass: Scalar },
    /// Schrage's flux at the vapour pressure `p_ref`, Pa, whose saturation
    /// temperature is `T_sat`.
    Schrage { sigma: Scalar, molar_mass: Scalar, p_ref: Scalar },
}

impl Kinetics {
    /// The case spellings.
    pub const MENU: [&'static str; 3] = ["none", "Tanasawa", "Schrage"];

    pub fn name(&self) -> &'static str {
        match self {
            Self::Equilibrium => "none",
            Self::Tanasawa { .. } => "Tanasawa",
            Self::Schrage { .. } => "Schrage",
        }
    }

    /// The case entries of the other kinetics, which this one does not read.
    pub fn unread(&self) -> &'static [&'static str] {
        match self {
            Self::Equilibrium => &["sigma", "molarMass", "pRef"],
            Self::Tanasawa { .. } => &["pRef"],
            Self::Schrage { .. } => &[],
        }
    }
}

/// The kinetics as the kernels take them (20.16g): which, Tanasawa's `h_i`
/// in W/(m^2 K), and Schrage's `L K p_ref/sqrt(T_sat)` in W/m^2 and `L M/R`
/// in K.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct KineticConstants {
    pub kind: Label,
    pub h_i: f64,
    pub flux: f64,
    pub b: f64,
}

impl KineticConstants {
    pub fn new(k: Kinetics, t_sat: f64, latent: f64, rho_v: f64) -> Self {
        let both = |s: Scalar| 2.0 * f64::from(s) / (2.0 - f64::from(s));
        let root = |w: Scalar| (f64::from(w) / (2.0 * std::f64::consts::PI * R_GAS)).sqrt();
        match k {
            Kinetics::Equilibrium => Self::default(),
            Kinetics::Tanasawa { sigma, molar_mass } => Self {
                kind: 1,
                h_i: both(sigma) * latent * latent * rho_v * root(molar_mass) / t_sat.powf(1.5),
                ..Self::default()
            },
            Kinetics::Schrage { sigma, molar_mass, p_ref } => Self {
                kind: 2,
                flux: latent * both(sigma) * root(molar_mass) * f64::from(p_ref) / t_sat.sqrt(),
                b: latent * f64::from(molar_mass) / R_GAS,
                ..Self::default()
            },
        }
    }
}

/// The links of one set of faces (`cuda/vof_interface_heat.cu`'s header).
struct Faces {
    side: DevBuf<Label>,
    a_p: DevBuf<Scalar>,
    a_n: DevBuf<Scalar>,
    across: DevBuf<Scalar>,
    area: DevBuf<Scalar>,
    reference: DevBuf<Scalar>,
}

impl Faces {
    fn new(gpu: &Gpu, n: usize) -> Result<Self> {
        let n = n.max(1);
        Ok(Self {
            side: gpu.zeros(n)?,
            a_p: gpu.zeros(n)?,
            a_n: gpu.zeros(n)?,
            across: gpu.zeros(n)?,
            area: gpu.zeros(n)?,
            reference: gpu.zeros(n)?,
        })
    }
}

/// One face's link, for a test or a diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Link {
    /// 1: the face's `P` is liquid, -1: its `N` is, 0: no interface.
    pub side: Label,
    /// W/K to the interface from `P` and from `N`, and from one past it to
    /// the other.
    pub a_p: f64,
    pub a_n: f64,
    pub across: f64,
    /// `|Sf| |n . e|`, m^2.
    pub area: f64,
    /// The kinetics' own reference temperature, K above `T_sat`.
    pub reference: f64,
}

/// What the interface did, over the last step and since the start
/// (SPEC-LIT 20.16).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HeatMeasure {
    /// kg out of the liquid since the start.
    pub evaporated_mass: f64,
    /// The heat used since the start over `L`, kg.
    pub heat_mass: f64,
    /// kg found and not yet applied.
    pub pending_mass: f64,
    /// W that reach the interface from the liquid and from the gas.
    pub liquid_heat: f64,
    pub vapour_heat: f64,
    /// `sum_f |Sf| |n . e|` over the crossing faces, m^2.
    pub area: f64,
    /// `sum alpha V (T - T_sat) / sum alpha V`, K.
    pub mean_superheat: f64,
}

/// §20.16's state. Allocated, and its kernels loaded, by
/// [`crate::vof::Vof::enable_phase_change`] for this model alone.
pub(crate) struct InterfaceHeat {
    t_sat: Scalar,
    latent: Scalar,
    rho1: Scalar,
    k: [Scalar; 2],
    /// `rho cp / Prt` of each phase.
    kt: [Scalar; 2],
    kinetic: KineticConstants,

    planes_k: CudaFunction,
    links_k: CudaFunction,
    links_boundary_k: CudaFunction,
    shift_k: CudaFunction,
    unshift_k: CudaFunction,
    rows_k: CudaFunction,
    found_k: CudaFunction,
    keep_k: CudaFunction,
    spill_k: CudaFunction,
    courant_k: CudaFunction,
    source_k: CudaFunction,
    measure_k: CudaFunction,
    liquid_heat_k: CudaFunction,

    width: DevBuf<Vec3>,
    grad: DevBuf<Vec3>,
    normal: DevBuf<Vec3>,
    dist: DevBuf<Scalar>,
    faces: Faces,
    b_faces: Faces,

    /// `T - T_sat` of the cells, now and at the step's start, and of the
    /// boundary's reference values. They keep the digits `T_sat + th` drops.
    th: DevBuf<Scalar>,
    th0: DevBuf<Scalar>,
    th_ref: DevBuf<Scalar>,

    /// kg per cell, + for evaporation: owed at the start of the next step;
    /// what this step's alpha solve is asked for; of that, what it has not
    /// applied; the overflow per unit area; what the last solve found.
    pend: DevBuf<Scalar>,
    want: DevBuf<Scalar>,
    left: DevBuf<Scalar>,
    over: DevBuf<Scalar>,
    found: DevBuf<Scalar>,
    sums: [DevBuf<Scalar>; 3],

    heat_mass: f64,
    evaporated_mass: f64,
}

impl InterfaceHeat {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        gpu: &Gpu,
        m: &GpuMesh,
        props: &VofProperties,
        th: &VofThermal,
        t_sat: Scalar,
        latent: Scalar,
        kinetics: Kinetics,
    ) -> Result<Self> {
        let g = KernelSet::new(gpu, crate::kernels::VOF_INTERFACE_GRAVITY)?;
        let k = KernelSet::new(gpu, crate::kernels::VOF_INTERFACE_HEAT)?;
        let (n, nl, nbf) = (m.n_cells.max(1), m.n_local().max(1), m.n_boundary_faces.max(1));
        Ok(Self {
            t_sat,
            latent,
            rho1: props.rho1,
            k: [th.kappa1, th.kappa2],
            kt: [props.rho1 * th.cp1 / th.prt, props.rho2 * th.cp2 / th.prt],
            kinetic: KineticConstants::new(kinetics, f64::from(t_sat), f64::from(latent), f64::from(props.rho2)),
            planes_k: g.func("vofInterfacePlanes")?,
            links_k: k.func("vofIhLinks")?,
            links_boundary_k: k.func("vofIhLinksBoundary")?,
            shift_k: k.func("vofIhShift")?,
            unshift_k: k.func("vofIhUnshift")?,
            rows_k: k.func("vofIhRows")?,
            found_k: k.func("vofIhFound")?,
            keep_k: k.func("vofIhKeep")?,
            spill_k: k.func("vofIhSpill")?,
            courant_k: k.func("vofIhCourant")?,
            source_k: k.func("vofIhSource")?,
            measure_k: k.func("vofIhMeasure")?,
            liquid_heat_k: k.func("vofIhLiquidHeat")?,
            width: gpu.upload(&Self::widths(gpu, m)?)?,
            grad: gpu.zeros(nl)?,
            normal: gpu.zeros(nl)?,
            dist: gpu.zeros(nl)?,
            faces: Faces::new(gpu, m.n_internal_faces)?,
            b_faces: Faces::new(gpu, nbf)?,
            th: gpu.zeros(nl)?,
            th0: gpu.zeros(nl)?,
            th_ref: gpu.zeros(nbf)?,
            pend: gpu.zeros(nl)?,
            want: gpu.zeros(nl)?,
            left: gpu.zeros(nl)?,
            over: gpu.zeros(nl)?,
            found: gpu.zeros(nl)?,
            sums: [gpu.zeros(n)?, gpu.zeros(n)?, gpu.zeros(n)?],
            heat_mass: 0.0,
            evaporated_mass: 0.0,
        })
    }

    /// (20.15c) from the device mesh: `enable_phase_change` is given no host
    /// one.
    fn widths(gpu: &Gpu, m: &GpuMesh) -> Result<Vec<Vec3>> {
        let n = m.n_cells;
        let mut s = vec![Vec3::ZERO; n.max(1)];
        let mut add = |c: Label, v: Vec3| {
            if let Some(x) = usize::try_from(c).ok().and_then(|c| s.get_mut(c)) {
                *x += Vec3::new(v.x.abs(), v.y.abs(), v.z.abs());
            }
        };
        let (sf, own, nei) = (gpu.download(&m.sf)?, gpu.download(&m.owner)?, gpu.download(&m.neighbour)?);
        for f in 0..m.n_internal_faces {
            add(own[f], sf[f]);
            add(nei[f], sf[f]);
        }
        let (b_sf, cells) = (gpu.download(&m.b_sf)?, gpu.download(&m.b_face_cells)?);
        for i in 0..m.n_boundary_faces {
            add(cells[i], b_sf[i]);
        }
        let v = gpu.download(&m.v)?;
        let w = |v: Scalar, s: Scalar| if s > 0.0 { 2.0 * v / s } else { 0.0 };
        for (s, &v) in s.iter_mut().zip(&v).take(n) {
            *s = Vec3::new(w(v, s.x), w(v, s.y), w(v, s.z));
        }
        Ok(s)
    }

    /// The top of a step: `th^{n-1}`.
    pub(crate) fn begin_step(&mut self, gpu: &Gpu, fldk: &FieldKernels, n: usize) -> Result<()> {
        field_ops::copy_field(gpu, fldk, &mut self.th0, &self.th, n)
    }

    /// (20.16f): what each cell is asked for, from what is owed, `alpha` as
    /// the step finds it and the links of the solve that found it.
    pub(crate) fn share_out(&mut self, gpu: &Gpu, m: &GpuMesh, alpha: &DevBuf<Scalar>) -> Result<()> {
        let n = m.n_cells;
        let nl = n as Label;
        unsafe {
            gpu.stream()
                .launch_builder(&self.keep_k)
                .arg(&mut self.want)
                .arg(&mut self.over)
                .arg(&self.pend)
                .arg(alpha)
                .arg(&m.v)
                .arg(&self.faces.side)
                .arg(&self.faces.area)
                .arg(&self.b_faces.side)
                .arg(&self.b_faces.area)
                .arg(&m.cf_offset)
                .arg(&m.cf_face)
                .arg(&m.bcf_offset)
                .arg(&m.bcf_face)
                .arg(&self.rho1)
                .arg(&nl)
                .launch(cfg_for(n))?;
            gpu.stream()
                .launch_builder(&self.spill_k)
                .arg(&mut self.want)
                .arg(&self.over)
                .arg(&self.faces.side)
                .arg(&self.faces.area)
                .arg(&self.b_faces.side)
                .arg(&self.b_faces.area)
                .arg(&m.owner)
                .arg(&m.neighbour)
                .arg(&m.b_nbr_cell)
                .arg(&m.b_nbr_face)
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

    /// The top of an outer pass's alpha solve: all of it is still to apply.
    pub(crate) fn begin_pass(&mut self, gpu: &Gpu, fldk: &FieldKernels, n: usize) -> Result<()> {
        field_ops::copy_field(gpu, fldk, &mut self.left, &self.want, n)
    }

    /// `co = max(co, |m|/(V dt) kpc)`, `m` what the cell can give or take.
    pub(crate) fn courant(
        &self,
        gpu: &Gpu,
        m: &GpuMesh,
        co: &mut DevBuf<Scalar>,
        alpha: &DevBuf<Scalar>,
        kpc_by_dt: Scalar,
    ) -> Result<()> {
        let n = m.n_cells;
        let nl = n as Label;
        unsafe {
            gpu.stream()
                .launch_builder(&self.courant_k)
                .arg(co)
                .arg(&self.want)
                .arg(alpha)
                .arg(&m.v)
                .arg(&self.rho1)
                .arg(&kpc_by_dt)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }

    /// One sub-cycle's source, with `to_go` of them left, this one included.
    pub(crate) fn source(
        &mut self,
        gpu: &Gpu,
        m: &GpuMesh,
        alpha: &mut DevBuf<Scalar>,
        mdot: &mut DevBuf<Scalar>,
        to_go: Label,
        dt: Scalar,
    ) -> Result<()> {
        let n = m.n_cells;
        let nl = n as Label;
        let (share, r_dt) = (1.0 / to_go as Scalar, 1.0 / dt);
        unsafe {
            gpu.stream()
                .launch_builder(&self.source_k)
                .arg(alpha)
                .arg(mdot)
                .arg(&mut self.left)
                .arg(&m.v)
                .arg(&self.rho1)
                .arg(&share)
                .arg(&r_dt)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }

    /// (20.16a) to (20.16c): the planes of `alpha`, then the links of every
    /// face, which take the crossing faces out of the energy equation's own
    /// conduction (`k_mag_sf`, left with the part that passes the interface)
    /// and convection (`rho_cp_phi`). `th` is `T - T_sat` ([`Self::shift`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn link(
        &mut self,
        gpu: &Gpu,
        fvk: &FvKernels,
        m: &GpuMesh,
        alpha: &GpuScalarField,
        grad: GradScheme,
        eps_n: Scalar,
        th: &DevBuf<Scalar>,
        nut: Option<&DevBuf<Scalar>>,
        k_mag_sf: &mut GpuSurfaceScalarField,
        rho_cp_phi: &mut GpuSurfaceScalarField,
    ) -> Result<()> {
        let (n, nif, nbf) = (m.n_cells, m.n_internal_faces, m.n_boundary_faces);
        fv::fvc_grad_scalar_scheme(gpu, fvk, &mut self.grad, alpha, m, grad)?;
        let (cl, eps_t) = (n as Label, 1e-6 as Scalar);
        unsafe {
            gpu.stream()
                .launch_builder(&self.planes_k)
                .arg(&mut self.normal)
                .arg(&mut self.dist)
                .arg(&alpha.f)
                .arg(&self.grad)
                .arg(&self.width)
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
                .arg(&eps_n)
                .arg(&cl)
                .launch(cfg_for(n))?;
        }
        let ([k1, k2], [t1, t2]) = (self.k, self.kt);
        let use_nut = Label::from(nut.is_some());
        let nut = nut.unwrap_or(&self.dist);
        let c = self.kinetic;
        let (kind, h_i, flux, b) = (c.kind, c.h_i as Scalar, c.flux as Scalar, c.b as Scalar);
        if nif > 0 {
            let (o, il) = (&mut self.faces, nif as Label);
            unsafe {
                gpu.stream()
                    .launch_builder(&self.links_k)
                    .arg(&mut o.side)
                    .arg(&mut o.a_p)
                    .arg(&mut o.a_n)
                    .arg(&mut o.across)
                    .arg(&mut o.area)
                    .arg(&mut o.reference)
                    .arg(&mut k_mag_sf.f)
                    .arg(&mut rho_cp_phi.f)
                    .arg(&alpha.f)
                    .arg(th)
                    .arg(&self.normal)
                    .arg(&self.dist)
                    .arg(nut)
                    .arg(&m.c)
                    .arg(&m.sf)
                    .arg(&m.weights)
                    .arg(&m.delta_coeffs)
                    .arg(&m.owner)
                    .arg(&m.neighbour)
                    .arg(&k1)
                    .arg(&k2)
                    .arg(&t1)
                    .arg(&t2)
                    .arg(&use_nut)
                    .arg(&kind)
                    .arg(&h_i)
                    .arg(&flux)
                    .arg(&b)
                    .arg(&self.t_sat)
                    .arg(&il)
                    .launch(cfg_for(nif))?;
            }
        }
        if nbf > 0 {
            let (o, bl) = (&mut self.b_faces, nbf as Label);
            unsafe {
                gpu.stream()
                    .launch_builder(&self.links_boundary_k)
                    .arg(&mut o.side)
                    .arg(&mut o.a_p)
                    .arg(&mut o.a_n)
                    .arg(&mut o.across)
                    .arg(&mut o.area)
                    .arg(&mut o.reference)
                    .arg(&mut k_mag_sf.bf)
                    .arg(&mut rho_cp_phi.bf)
                    .arg(&alpha.f)
                    .arg(th)
                    .arg(&self.normal)
                    .arg(&self.dist)
                    .arg(nut)
                    .arg(&m.c)
                    .arg(&m.b_sf)
                    .arg(&m.b_cf)
                    .arg(&m.b_weights)
                    .arg(&m.b_delta_coeffs)
                    .arg(&m.b_face_cells)
                    .arg(&m.b_nbr_cell)
                    .arg(&m.b_nbr_face)
                    .arg(&k1)
                    .arg(&k2)
                    .arg(&t1)
                    .arg(&t2)
                    .arg(&use_nut)
                    .arg(&kind)
                    .arg(&h_i)
                    .arg(&flux)
                    .arg(&b)
                    .arg(&self.t_sat)
                    .arg(&bl)
                    .launch(cfg_for(nbf))?;
            }
        }
        Ok(())
    }

    fn launch_shift(gpu: &Gpu, f: &CudaFunction, a: &mut DevBuf<Scalar>, b: &DevBuf<Scalar>, t: Scalar, n: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let nl = n as Label;
        unsafe {
            gpu.stream().launch_builder(f).arg(a).arg(b).arg(&t).arg(&nl).launch(cfg_for(n))?;
        }
        Ok(())
    }

    /// `T` becomes `T - T_sat` in `t`'s cells, old cells and reference
    /// values, until [`Self::unshift`].
    pub(crate) fn shift(&mut self, gpu: &Gpu, m: &GpuMesh, t: &mut GpuScalarField) -> Result<()> {
        let (n, nbf) = (m.n_cells, m.n_boundary_faces);
        Self::launch_shift(gpu, &self.shift_k, &mut self.th, &t.f, self.t_sat, n)?;
        Self::launch_shift(gpu, &self.shift_k, &mut self.th0, &t.f0, self.t_sat, n)?;
        Self::launch_shift(gpu, &self.shift_k, &mut self.th_ref, &t.ref_value, self.t_sat, nbf)?;
        self.swap(t);
        Ok(())
    }

    fn swap(&mut self, t: &mut GpuScalarField) {
        std::mem::swap(&mut self.th, &mut t.f);
        std::mem::swap(&mut self.th0, &mut t.f0);
        std::mem::swap(&mut self.th_ref, &mut t.ref_value);
    }

    /// `T = T_sat + th` in the cells; the caller evaluates the faces.
    pub(crate) fn unshift(&mut self, gpu: &Gpu, m: &GpuMesh, t: &mut GpuScalarField) -> Result<()> {
        self.swap(t);
        Self::launch_shift(gpu, &self.unshift_k, &mut t.f, &self.th, self.t_sat, m.n_cells)
    }

    /// (20.16d): the links' part of every row.
    pub(crate) fn rows(&self, gpu: &Gpu, m: &GpuMesh, a: &mut GpuLduMatrix) -> Result<()> {
        let n = m.n_cells;
        let nl = n as Label;
        unsafe {
            gpu.stream()
                .launch_builder(&self.rows_k)
                .arg(&mut a.diag)
                .arg(&mut a.source)
                .arg(&self.faces.a_p)
                .arg(&self.faces.a_n)
                .arg(&self.faces.reference)
                .arg(&self.b_faces.a_p)
                .arg(&self.b_faces.reference)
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

    /// (20.16e), after [`Self::unshift`]: what the solved `th` gave the
    /// interface, owed to the next step.
    pub(crate) fn find(&mut self, gpu: &Gpu, m: &GpuMesh, dt: Scalar) -> Result<()> {
        let n = m.n_cells;
        let nl = n as Label;
        let by = dt / self.latent;
        let (f, b) = (&self.faces, &self.b_faces);
        unsafe {
            gpu.stream()
                .launch_builder(&self.found_k)
                .arg(&mut self.pend)
                .arg(&mut self.found)
                .arg(&self.left)
                .arg(&self.th)
                .arg(&f.side)
                .arg(&f.a_p)
                .arg(&f.a_n)
                .arg(&f.reference)
                .arg(&b.side)
                .arg(&b.a_p)
                .arg(&b.a_n)
                .arg(&b.reference)
                .arg(&m.owner)
                .arg(&m.neighbour)
                .arg(&m.b_nbr_cell)
                .arg(&m.cf_offset)
                .arg(&m.cf_face)
                .arg(&m.cf_own)
                .arg(&m.bcf_offset)
                .arg(&m.bcf_face)
                .arg(&by)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }
}

/// `sum x` over `n` cells, reduced in f64 in both builds.
fn total(gpu: &Gpu, k: &SolverKernels, ws: &mut SolverWorkspace, x: &DevBuf<Scalar>, n: usize) -> Result<f64> {
    solver::device_sum(gpu, k, &mut ws.num, x, &mut ws.partials, n)?;
    Ok(f64::from(gpu.download(&ws.num)?[0]))
}

impl InterfaceHeat {
    /// The end of a step: the ledger's two totals. `applied` is `V mdot` per
    /// cell, + for condensation.
    pub(crate) fn close_step(
        &mut self,
        gpu: &Gpu,
        k: &SolverKernels,
        ws: &mut SolverWorkspace,
        applied: &DevBuf<Scalar>,
        dt: Scalar,
        n: usize,
    ) -> Result<()> {
        self.evaporated_mass -= f64::from(dt) * total(gpu, k, ws, applied, n)?;
        self.heat_mass += total(gpu, k, ws, &self.found, n)?;
        Ok(())
    }

    /// [`HeatMeasure`] of the last solve; writes nothing a step reads.
    pub(crate) fn measure(
        &mut self,
        gpu: &Gpu,
        k: &SolverKernels,
        ws: &mut SolverWorkspace,
        m: &GpuMesh,
        alpha: &DevBuf<Scalar>,
        liquid: f64,
    ) -> Result<HeatMeasure> {
        let n = m.n_cells;
        let nl = n as Label;
        let (f, b) = (&self.faces, &self.b_faces);
        let [ql, qv, area] = &mut self.sums;
        unsafe {
            gpu.stream()
                .launch_builder(&self.measure_k)
                .arg(&mut *ql)
                .arg(&mut *qv)
                .arg(&mut *area)
                .arg(&self.th)
                .arg(&f.side)
                .arg(&f.a_p)
                .arg(&f.a_n)
                .arg(&f.across)
                .arg(&f.area)
                .arg(&f.reference)
                .arg(&b.side)
                .arg(&b.a_p)
                .arg(&b.across)
                .arg(&b.area)
                .arg(&b.reference)
                .arg(&m.owner)
                .arg(&m.neighbour)
                .arg(&m.b_nbr_cell)
                .arg(&m.cf_offset)
                .arg(&m.cf_face)
                .arg(&m.cf_own)
                .arg(&m.bcf_offset)
                .arg(&m.bcf_face)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        let mut out = HeatMeasure {
            evaporated_mass: self.evaporated_mass,
            heat_mass: self.heat_mass,
            pending_mass: total(gpu, k, ws, &self.pend, n)?,
            liquid_heat: total(gpu, k, ws, ql, n)?,
            vapour_heat: total(gpu, k, ws, qv, n)?,
            area: total(gpu, k, ws, area, n)?,
            mean_superheat: 0.0,
        };
        unsafe {
            gpu.stream()
                .launch_builder(&self.liquid_heat_k)
                .arg(&mut *ql)
                .arg(alpha)
                .arg(&self.th)
                .arg(&m.v)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        if liquid > 0.0 {
            out.mean_superheat = total(gpu, k, ws, ql, n)? / liquid;
        }
        Ok(out)
    }

    /// `T - T_sat` of the cells, from the last solve.
    pub(crate) fn superheat(&self) -> &DevBuf<Scalar> {
        &self.th
    }

    /// kg owed per cell, + for evaporation.
    pub(crate) fn pending(&self) -> &DevBuf<Scalar> {
        &self.pend
    }

    /// Every link of the last solve: the internal faces, then the boundary's.
    pub(crate) fn links(&self, gpu: &Gpu, m: &GpuMesh) -> Result<[Vec<Link>; 2]> {
        let read = |f: &Faces, n: usize| -> Result<Vec<Link>> {
            let side = gpu.download(&f.side)?;
            let [a, b, c, d, e] = [&f.a_p, &f.a_n, &f.across, &f.area, &f.reference].map(|x| gpu.download(x));
            let (a, b, c, d, e) = (a?, b?, c?, d?, e?);
            let w = |x: Scalar| f64::from(x);
            Ok((0..n)
                .map(|i| Link {
                    side: side[i],
                    a_p: w(a[i]),
                    a_n: w(b[i]),
                    across: w(c[i]),
                    area: w(d[i]),
                    reference: w(e[i]),
                })
                .collect())
        };
        Ok([read(&self.faces, m.n_internal_faces)?, read(&self.b_faces, m.n_boundary_faces)?])
    }
}

/// An f64 twin of `cuda/vof_interface_heat.cu`, whose readers it follows line
/// for line in f64 whatever the build's precision.
pub mod twin {
    use super::{KineticConstants, Link};
    use crate::mesh::HostMesh;
    use crate::vof_interface_gravity::twin::{crossing, Plane};
    use crate::DVec3;

    /// One crossing face between `P` and `N`, `d` apart: the liquid fraction,
    /// `T - T_sat` and conductivity of both (20.16b), (20.16c), (20.16g).
    #[allow(clippy::too_many_arguments)]
    pub fn link(
        alpha: [f64; 2],
        planes: [&Plane; 2],
        d: DVec3,
        s_f: DVec3,
        at_face: f64,
        k: [f64; 2],
        th: [f64; 2],
        c: &KineticConstants,
        t_sat: f64,
    ) -> Link {
        let Some((mut s, n)) = crossing(alpha[0], alpha[1], planes[0], planes[1], d) else {
            return Link::default();
        };
        let bare = |p: &Plane| p.n.dot(d).abs() <= 1e-6 * d.mag();
        if bare(planes[0]) && bare(planes[1]) {
            s = at_face;
        }
        let liquid = alpha[0] >= 0.5;
        let g = |k: f64, s: f64| k * s_f.mag() / (s.max(1e-3) * d.mag());
        let (gp, gn) = (g(k[0], s), g(k[1], 1.0 - s));
        let area = n.dot(s_f).abs();
        let side = if liquid { 1 } else { -1 };
        if c.kind == 0 {
            return Link { side, a_p: gp, a_n: gn, across: 0.0, area, reference: 0.0 };
        }
        let (mut h, mut reference) = (c.h_i, 0.0);
        if c.kind == 2 {
            let gas = (t_sat / (t_sat + th[usize::from(liquid)])).sqrt();
            // The root of the face's balance, by bisection.
            let q = |tg: f64| {
                let t = t_sat + tg;
                c.flux * ((c.b * tg / (t_sat * t)).exp() * (t_sat / t).sqrt() - gas)
            };
            let f = |tg: f64| gp * (th[0] - tg) + gn * (th[1] - tg) - area * q(tg);
            let most = 0.5 * t_sat;
            let (mut lo, mut hi) = (-most, most);
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if f(mid) > 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let tg = 0.5 * (lo + hi);
            let t = t_sat + tg;
            h = (q(tg) + c.flux * gas) * (c.b / (t * t) - 0.5 / t);
            reference = tg - q(tg) / h;
        }
        let gi = h * area;
        let sum = gp + gn + gi;
        Link { side, a_p: gp * gi / sum, a_n: gn * gi / sum, across: gp * gn / sum, area, reference }
    }

    /// [`link`] of every face: the internal ones, then the boundary's.
    pub fn links(
        hm: &HostMesh,
        alpha: &[f64],
        planes: &[Plane],
        k: &[f64],
        th: &[f64],
        c: &KineticConstants,
        t_sat: f64,
    ) -> [Vec<Link>; 2] {
        let x = hm.geom64();
        let one = |p: usize, n: usize, d: DVec3, s: DVec3, at: f64| {
            link([alpha[p], alpha[n]], [&planes[p], &planes[n]], d, s, at, [k[p], k[n]], [th[p], th[n]], c, t_sat)
        };
        let internal = (0..hm.n_internal_faces)
            .map(|f| {
                let (p, n) = (hm.owner[f] as usize, hm.neighbour[f] as usize);
                one(p, n, x.c[n] - x.c[p], x.sf[f], 1.0 - x.weights[f])
            })
            .collect();
        let boundary = (0..hm.n_boundary_faces)
            .map(|i| {
                let p = hm.b_face_cells[i] as usize;
                let (Ok(n), Ok(j)) = (usize::try_from(hm.b_nbr_cell[i]), usize::try_from(hm.b_nbr_face[i])) else {
                    return Link::default();
                };
                let d = x.b_cf[i] - x.c[p] + x.c[n] - x.b_cf[j];
                one(p, n, d, x.b_sf[i], 1.0 - x.b_weights[i])
            })
            .collect();
        [internal, boundary]
    }

    /// Per cell, its faces that carry a link: the face's link, whether the
    /// cell is its `P`, the cell across and the link's own face of a couple.
    fn faces<'a>(hm: &HostMesh, l: &'a [Vec<Link>; 2]) -> Vec<Vec<(&'a Link, bool, usize)>> {
        let mut out = vec![Vec::new(); hm.n_cells];
        for (f, k) in l[0].iter().enumerate().filter(|(_, k)| k.side != 0) {
            let (p, n) = (hm.owner[f] as usize, hm.neighbour[f] as usize);
            out[p].push((k, true, n));
            out[n].push((k, false, p));
        }
        for (i, k) in l[1].iter().enumerate().filter(|(_, k)| k.side != 0) {
            out[hm.b_face_cells[i] as usize].push((k, true, hm.b_nbr_cell[i] as usize));
        }
        out
    }

    /// (20.16e): the mass each cell finds in `dt`.
    pub fn found(hm: &HostMesh, l: &[Vec<Link>; 2], th: &[f64], dt_by_l: f64) -> Vec<f64> {
        faces(hm, l)
            .iter()
            .enumerate()
            .map(|(c, fs)| {
                fs.iter()
                    .map(|&(k, own, other)| {
                        let (p, n) = if own { (c, other) } else { (other, c) };
                        let q = k.a_p * (th[p] - k.reference) + k.a_n * (th[n] - k.reference);
                        let liquid = (k.side > 0) == own;
                        if (q > 0.0) != liquid {
                            q * dt_by_l
                        } else {
                            0.0
                        }
                    })
                    .sum()
            })
            .collect()
    }

    /// (20.16f): what each cell is asked for out of what is owed.
    pub fn share_out(hm: &HostMesh, l: &[Vec<Link>; 2], pend: &[f64], alpha: &[f64], rho1: f64) -> Vec<f64> {
        let fs = faces(hm, l);
        let v = hm.geom64().v;
        let mut want = pend.to_vec();
        let mut over = vec![0.0; hm.n_cells];
        for c in 0..hm.n_cells {
            let (m, a) = (pend[c], alpha[c].clamp(0.0, 1.0));
            let gives_first = (m > 0.0) != (alpha[c] >= 0.5);
            let room = rho1 * v[c] * if m > 0.0 { a } else { 1.0 - a };
            let w: f64 = fs[c].iter().map(|(k, ..)| k.area).sum();
            if m != 0.0 && gives_first && m.abs() > room && w > 0.0 {
                want[c] = room.copysign(m);
                over[c] = (m - want[c]) / w;
            }
        }
        for c in 0..hm.n_cells {
            want[c] += fs[c].iter().map(|&(k, _, other)| k.area * over[other]).sum::<f64>();
        }
        want
    }
}
