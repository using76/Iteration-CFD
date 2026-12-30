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
//! side to the interface, where §20.15's plane cuts the face's line, and the
//! heat that arrives there makes the mass. Each phase has its own temperature
//! (SLO-02b), carried by its own flux. This module holds the kinetics, the
//! device state with its launches, the ledger (heat used against mass applied
//! and mass still owed) and an f64 host twin of `cuda/vof_interface_heat.cu`.
//! [`crate::vof::Vof`] calls it from §20.8's hook and from the energy solve,
//! for this model alone.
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
use crate::gas_law::GasSpace;
use crate::step_graph::{number, Slot};
use crate::vof::{Gather, VofProperties, VofThermal};
use crate::vof_gas_space::GasTank;
use crate::vof_interface_layer::{at_rest, first_layer, unbroken, Energy, FirstSurface, Layer, LayerStep, Renewal, Strain, SurfaceLayer};
use crate::{DVec3, Label, Scalar, Vec3};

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

/// The kinetics as the kernels take them (20.16i): which, Tanasawa's `h_i`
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
    s: DevBuf<Scalar>,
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
            s: gpu.zeros(n)?,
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
    /// `sum alpha V th / sum alpha V` of the liquid's own `th`, K.
    pub mean_superheat: f64,
    /// s, the age that gives the area's mean flux; with `layer age` alone,
    /// and where there is a surface.
    pub mean_age: Option<f64>,
    /// What the liquid and the gas lose of their mechanical energy, with `renewal breaking`
    /// alone (SPEC-LIT 20.17).
    pub energy: Option<Energy>,
}

/// §20.16's state. Allocated, and its kernels loaded, by
/// [`crate::vof::Vof::enable_phase_change`] for this model alone.
pub(crate) struct InterfaceHeat {
    t_sat: Scalar,
    latent: Scalar,
    rho1: Scalar,
    k: [Scalar; 2],
    cp: [Scalar; 2],
    /// `rho cp / Prt` of each phase.
    kt: [Scalar; 2],
    rho_cp: [Scalar; 2],
    kinetic: KineticConstants,

    planes_k: CudaFunction,
    links_k: CudaFunction,
    links_boundary_k: CudaFunction,
    read_k: CudaFunction,
    shift_k: CudaFunction,
    write_k: CudaFunction,
    conduction_k: CudaFunction,
    conduction_boundary_k: CudaFunction,
    limited_k: CudaFunction,
    rows_k: CudaFunction,
    found_k: CudaFunction,
    settle_k: CudaFunction,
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
    /// The links of the last solve's `alpha`, and those of the `alpha` its
    /// step started from, of which only the place is read.
    faces: Faces,
    b_faces: Faces,
    faces0: Faces,
    b_faces0: Faces,
    /// The mesh's lines ([`Self::lines`]): the length of each face's, and the
    /// face opposite to it in each of its cells.
    len: DevBuf<Scalar>,
    b_len: DevBuf<Scalar>,
    opp: DevBuf<Label>,
    b_opp: DevBuf<Label>,

    /// `T - T_sat` of the liquid and of the gas, now and at the step's start,
    /// and of the boundary's reference values. They keep the digits
    /// `T_sat + th` drops. `written` is the `T` they last gave.
    pub(crate) th: [DevBuf<Scalar>; 2],
    pub(crate) th0: [DevBuf<Scalar>; 2],
    pub(crate) th_ref: DevBuf<Scalar>,
    written: DevBuf<Scalar>,

    /// `v_k rho_k cp_k` of each phase, now and at the step's start.
    pub(crate) rc: [DevBuf<Scalar>; 2],
    pub(crate) rc0: [DevBuf<Scalar>; 2],
    /// Of the phase being solved: its heat-capacity flux, its conduction and
    /// the ties of (20.16e), and the limited part of its convection.
    pub(crate) flux: GpuSurfaceScalarField,
    pub(crate) k_mag_sf: GpuSurfaceScalarField,
    pub(crate) tie: GpuSurfaceScalarField,
    corr: DevBuf<Scalar>,
    /// The boundary's flux out of the cells that hold less than half of the
    /// phase, which leaves at the cell's `th` whatever the patch holds.
    b_out: DevBuf<Scalar>,
    /// (20.16f): `cp m`, W/K, where what changes phase gives its superheat up.
    gives: [DevBuf<Scalar>; 2],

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

    /// §20.17's state, for `layer age` alone.
    pub(crate) layer: Option<Layer>,
    none: DevBuf<f64>,
    /// §20.21's state, for a closed tank alone.
    pub(crate) gas: Option<GasTank>,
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
        layer: SurfaceLayer,
        space: Option<&GasSpace>,
    ) -> Result<Self> {
        let g = KernelSet::new(gpu, crate::kernels::VOF_INTERFACE_GRAVITY)?;
        // One module holds the state its kernels read (SPEC-LIT 20.21).
        let closed = space.map(|_| KernelSet::new(gpu, crate::kernels::VOF_GAS_SPACE)).transpose()?;
        let open = if closed.is_none() { Some(KernelSet::new(gpu, crate::kernels::VOF_INTERFACE_HEAT)?) } else { None };
        let k = closed.as_ref().or(open.as_ref()).expect("one of the two");
        let gas = match (space, &closed) {
            (Some(s), Some(k)) => Some(GasTank::new(gpu, m, k, s, props, th, [t_sat, latent])?),
            _ => None,
        };
        let (n, nl, nif, nbf) = (m.n_cells.max(1), m.n_local().max(1), m.n_internal_faces, m.n_boundary_faces.max(1));
        let two = |n: usize| -> Result<[DevBuf<Scalar>; 2]> { Ok([gpu.zeros(n)?, gpu.zeros(n)?]) };
        let (len, b_len, opp, b_opp) = Self::lines(gpu, m)?;
        let layer = match layer {
            SurfaceLayer::Resolved => None,
            SurfaceLayer::Age { initial, strain, renewal } => {
                let does = [strain == Strain::Resolved, renewal == Some(Renewal::Breaking)];
                let a = [th.kappa1 / (props.rho1 * th.cp1), th.kappa2 / (props.rho2 * th.cp2)];
                let thin = f64::from(props.rho2) / f64::from(props.rho1);
                Some(Layer::new(gpu, m, initial, does, a, props.mu1 / props.rho1, thin, closed.as_ref())?)
            }
        };
        Ok(Self {
            t_sat,
            latent,
            rho1: props.rho1,
            k: [th.kappa1, th.kappa2],
            cp: [th.cp1, th.cp2],
            kt: [props.rho1 * th.cp1 / th.prt, props.rho2 * th.cp2 / th.prt],
            rho_cp: [props.rho1 * th.cp1, props.rho2 * th.cp2],
            kinetic: KineticConstants::new(kinetics, f64::from(t_sat), f64::from(latent), f64::from(props.rho2)),
            planes_k: g.func("vofInterfacePlanes")?,
            links_k: k.func("vofIhLinks")?,
            links_boundary_k: k.func("vofIhLinksBoundary")?,
            read_k: k.func("vofIhRead")?,
            shift_k: k.func("vofIhShift")?,
            write_k: k.func("vofIhWrite")?,
            conduction_k: k.func("vofIhConduction")?,
            conduction_boundary_k: k.func("vofIhConductionBoundary")?,
            limited_k: k.func("vofIhLimited")?,
            rows_k: k.func("vofIhRows")?,
            found_k: k.func("vofIhFound")?,
            settle_k: k.func("vofIhSettle")?,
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
            faces: Faces::new(gpu, nif)?,
            b_faces: Faces::new(gpu, nbf)?,
            faces0: Faces::new(gpu, nif)?,
            b_faces0: Faces::new(gpu, nbf)?,
            len: gpu.upload(&len)?,
            b_len: gpu.upload(&b_len)?,
            opp: gpu.upload(&opp)?,
            b_opp: gpu.upload(&b_opp)?,
            th: two(nl)?,
            th0: two(nl)?,
            th_ref: gpu.zeros(nbf)?,
            written: gpu.zeros(nl)?,
            rc: two(nl)?,
            rc0: two(nl)?,
            flux: GpuSurfaceScalarField::zeros(gpu, m, "phaseRhoCpPhi")?,
            k_mag_sf: GpuSurfaceScalarField::zeros(gpu, m, "phaseKappaMagSf")?,
            tie: GpuSurfaceScalarField::zeros(gpu, m, "phaseTie")?,
            corr: gpu.zeros(nif + nbf)?,
            b_out: gpu.zeros(nbf)?,
            gives: two(nl)?,
            pend: gpu.zeros(nl)?,
            want: gpu.zeros(nl)?,
            left: gpu.zeros(nl)?,
            over: gpu.zeros(nl)?,
            found: gpu.zeros(nl)?,
            sums: [gpu.zeros(n)?, gpu.zeros(n)?, gpu.zeros(n)?],
            heat_mass: 0.0,
            evaporated_mass: 0.0,
            layer,
            none: gpu.zeros(1)?,
            gas,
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

    /// SPEC-LIT 20.17: the liquid at rest, before the first step of a run whose
    /// surface may break, from `alpha` as it starts. On the host, once.
    pub(crate) fn find_rest(&mut self, gpu: &Gpu, m: &GpuMesh, alpha: &DevBuf<Scalar>, g: DVec3) -> Result<()> {
        let Some(l) = self.layer.as_mut().filter(|l| l.needs_rest()) else { return Ok(()) };
        let wide = |v: &Vec3| DVec3::new(f64::from(v.x), f64::from(v.y), f64::from(v.z));
        let n = m.n_cells;
        let c: Vec<DVec3> = gpu.download(&m.c)?.iter().take(n).map(wide).collect();
        let w: Vec<DVec3> = Self::widths(gpu, m)?.iter().take(n).map(wide).collect();
        let v: Vec<f64> = gpu.download(&m.v)?.iter().take(n).map(|v| f64::from(*v)).collect();
        let volume = gpu.download(alpha)?.iter().zip(&v).map(|(a, v)| f64::from(*a) * v).sum();
        let (mode, level) = at_rest(&c, &w, &v, g, volume);
        let unbroken = unbroken(mode, level, volume, g.mag());
        l.set_energy(gpu, &Energy { share: 1.0, mode, level, unbroken, ..Energy::default() })
    }

    /// SPEC-LIT 20.17: [`Layer::place`] at the end of a step, on the planes its
    /// last energy solve left.
    pub(crate) fn place_liquid(&mut self, gpu: &Gpu, m: &GpuMesh, alpha: &DevBuf<Scalar>) -> Result<()> {
        match self.layer.as_mut() {
            Some(l) => l.place(gpu, m, [alpha, &m.v], [&self.normal, &self.width], true),
            None => Ok(()),
        }
    }

    /// The lines of the mesh, on the host: the distance between the centres of
    /// each face's cells (from the centre to the face where there is but one)
    /// and, for each cell of a face, the face opposite to it there, or -1: the
    /// one whose direction from the centre is nearest to the reverse, if it is
    /// within 37 degrees of it. A hexahedron has one for every face, a
    /// tetrahedron none. Faces are numbered as in `cuda/vof_interface_heat.cu`.
    #[allow(clippy::type_complexity)]
    fn lines(gpu: &Gpu, m: &GpuMesh) -> Result<(Vec<Scalar>, Vec<Scalar>, Vec<Label>, Vec<Label>)> {
        let (nif, nbf) = (m.n_internal_faces, m.n_boundary_faces);
        let v = |v: Vec3| DVec3::new(f64::from(v.x), f64::from(v.y), f64::from(v.z));
        let (c, own, nei) = (gpu.download(&m.c)?, gpu.download(&m.owner)?, gpu.download(&m.neighbour)?);
        let (cells, b_cf) = (gpu.download(&m.b_face_cells)?, gpu.download(&m.b_cf)?);
        let (nbr, mate) = (gpu.download(&m.b_nbr_cell)?, gpu.download(&m.b_nbr_face)?);
        let mut around: Vec<Vec<(usize, DVec3)>> = vec![Vec::new(); m.n_cells];
        let (mut len, mut b_len) = (vec![0.0; nif.max(1)], vec![0.0; nbf.max(1)]);
        for f in 0..nif {
            let (p, n) = (own[f] as usize, nei[f] as usize);
            let d = v(c[n]) - v(c[p]);
            len[f] = d.mag() as Scalar;
            around[p].push((f, d));
            around[n].push((f, DVec3::ZERO - d));
        }
        for i in 0..nbf {
            let p = cells[i] as usize;
            let mut d = v(b_cf[i]) - v(c[p]);
            if let (Ok(n), Ok(j)) = (usize::try_from(nbr[i]), usize::try_from(mate[i])) {
                d = d + v(c[n]) - v(b_cf[j]);
            }
            b_len[i] = d.mag() as Scalar;
            around[p].push((nif + i, d));
        }
        let (mut opp, mut b_opp) = (vec![-1; (2 * nif).max(1)], vec![-1; nbf.max(1)]);
        for (cell, faces) in around.iter().enumerate() {
            for &(g, d) in faces {
                let cos = |&(_, e): &(usize, DVec3)| d.dot(e) / (d.mag() * e.mag());
                let Some(o) = faces.iter().min_by(|a, b| cos(a).total_cmp(&cos(b))).filter(|o| cos(o) < -0.8) else {
                    continue;
                };
                let slot = match g.checked_sub(nif) {
                    Some(i) => &mut b_opp[i],
                    None => &mut opp[2 * g + usize::from(own[g] as usize != cell)],
                };
                *slot = o.0 as Label;
            }
        }
        Ok((len, b_len, opp, b_opp))
    }

    /// The top of a step, or `Vof::initialise`: both phases take `T` where a
    /// caller wrote it, `th^{n-1}`, and the interface in `alpha^{n-1}`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_step(
        &mut self,
        gpu: &Gpu,
        fvk: &FvKernels,
        fldk: &FieldKernels,
        m: &GpuMesh,
        t: &GpuScalarField,
        alpha: &GpuScalarField,
        grad: GradScheme,
        eps_n: Scalar,
    ) -> Result<()> {
        let n = m.n_cells;
        let nl = n as Label;
        let [th_l, th_g] = &mut self.th;
        unsafe {
            gpu.stream()
                .launch_builder(&self.read_k)
                .arg(th_l)
                .arg(th_g)
                .arg(&mut self.written)
                .arg(&t.f)
                .arg(&self.t_sat)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        for (old, now) in self.th0.iter_mut().zip(&self.th) {
            field_ops::copy_field(gpu, fldk, old, now, n)?;
        }
        std::mem::swap(&mut self.faces, &mut self.faces0);
        std::mem::swap(&mut self.b_faces, &mut self.b_faces0);
        self.link(gpu, fvk, m, alpha, grad, eps_n, None, None)?;
        std::mem::swap(&mut self.faces, &mut self.faces0);
        std::mem::swap(&mut self.b_faces, &mut self.b_faces0);
        if let Some(l) = self.layer.as_mut() {
            field_ops::copy_field(gpu, fldk, &mut l.age0, &l.age, n)?;
            l.begin_step();
            l.place(gpu, m, [&alpha.f, &m.v], [&self.normal, &self.width], false)?;
            l.follow_pressure(gpu, m, &alpha.f, &self.normal, &self.th0)?;
        }
        Ok(())
    }

    /// SPEC-LIT 20.17: the temperatures under a layer of `initialAge`, at a
    /// first start, on the planes [`Self::begin_step`] left; and `T` of them.
    /// Nothing without an age. The caller evaluates `T`'s faces.
    pub(crate) fn seed_layer(&mut self, gpu: &Gpu, m: &GpuMesh, t: &mut GpuScalarField, alpha: &DevBuf<Scalar>) -> Result<bool> {
        let Some(l) = self.layer.as_ref().filter(|l| l.initial > 0.0) else { return Ok(false) };
        let n = m.n_cells;
        let wide = |b: &DevBuf<Vec3>| -> Result<Vec<DVec3>> {
            let v = |v: &Vec3| DVec3::new(f64::from(v.x), f64::from(v.y), f64::from(v.z));
            Ok(gpu.download(b)?.iter().take(n).map(v).collect())
        };
        let (c, normal, dist) = (wide(&m.c)?, wide(&self.normal)?, gpu.download(&self.dist)?);
        let a: Vec<f64> = gpu.download(alpha)?.iter().take(n).map(|a| f64::from(*a)).collect();
        let plane = |c: usize| twin::Plane { n: normal[c], dist: f64::from(dist[c]) };
        let mut points = Vec::new();
        let mut cut = |p: usize, o: usize, d: DVec3, at: f64| {
            let (x, y) = (plane(p), plane(o));
            if let Some((s, n)) = twin::crossing(a[p], a[o], &x, &y, d) {
                let s = if x.n.mag() == 0.0 && y.n.mag() == 0.0 { at } else { s };
                points.push((p, c[p] + d * s, n));
            }
        };
        let (own, nei, w) = (gpu.download(&m.owner)?, gpu.download(&m.neighbour)?, gpu.download(&m.weights)?);
        let pairs: Vec<[usize; 2]> = (0..m.n_internal_faces).map(|f| [own[f] as usize, nei[f] as usize]).collect();
        for (&[p, o], w) in pairs.iter().zip(&w) {
            cut(p, o, c[o] - c[p], 1.0 - f64::from(*w));
        }
        let (cells, nbr, mate) = (gpu.download(&m.b_face_cells)?, gpu.download(&m.b_nbr_cell)?, gpu.download(&m.b_nbr_face)?);
        let (b_cf, b_w) = (gpu.download(&m.b_cf)?, gpu.download(&m.b_weights)?);
        let v = |v: Vec3| DVec3::new(f64::from(v.x), f64::from(v.y), f64::from(v.z));
        for i in 0..m.n_boundary_faces {
            let p = cells[i] as usize;
            if let (Ok(o), Ok(j)) = (usize::try_from(nbr[i]), usize::try_from(mate[i])) {
                cut(p, o, v(b_cf[i]) - c[p] + c[o] - v(b_cf[j]), 1.0 - f64::from(b_w[i]));
            }
        }
        let g = FirstSurface { c, width: wide(&self.width)?, alpha: a, points, pairs };
        let share = first_layer(&g, l.root_a.map(|r| 2.0 * f64::from(r) * f64::from(l.initial).sqrt()));

        let mut now = [gpu.download(&self.th[0])?, gpu.download(&self.th[1])?];
        let mut tt = gpu.download(&t.f)?;
        for c in 0..n {
            for (th, share) in now.iter_mut().zip(&share) {
                th[c] = (f64::from(th[c]) * share[c]) as Scalar;
            }
            let hold = [g.alpha[c] * f64::from(self.rho_cp[0]), (1.0 - g.alpha[c]) * f64::from(self.rho_cp[1])];
            let mixed = (hold[0] * f64::from(now[0][c]) + hold[1] * f64::from(now[1][c])) / (hold[0] + hold[1]);
            tt[c] = (f64::from(self.t_sat) + mixed) as Scalar;
        }
        for (k, th) in now.iter().enumerate() {
            gpu.write(&mut self.th[k], th)?;
            gpu.write(&mut self.th0[k], th)?;
        }
        gpu.write(&mut t.f, &tt)?;
        gpu.write(&mut self.written, &tt)?;
        Ok(true)
    }

    /// What a checkpoint keeps: `th` of the liquid and of the gas, the `T`
    /// they last gave, the mass owed; and the ledger's two totals.
    pub(crate) fn kept(&self) -> ([&DevBuf<Scalar>; 4], [f64; 2]) {
        let [liquid, gas] = &self.th;
        ([liquid, gas, &self.written, &self.pend], [self.evaporated_mass, self.heat_mass])
    }

    /// [`Self::kept`], put back. The caller follows with [`Self::link`], which
    /// finds the sides and the areas the next step shares the mass out by.
    pub(crate) fn restore(&mut self, gpu: &Gpu, fields: [&[Scalar]; 4], totals: [f64; 2]) -> Result<()> {
        let [liquid, gas] = &mut self.th;
        for (to, from) in [liquid, gas, &mut self.written, &mut self.pend].into_iter().zip(fields) {
            gpu.write(to, from)?;
        }
        [self.evaporated_mass, self.heat_mass] = totals;
        Ok(())
    }

    /// J/kg.
    pub(crate) fn latent(&self) -> Scalar {
        self.latent
    }

    /// The `T` the phases last gave, for one `initialise` has written over
    /// ([`Self::seed_layer`]); nothing without that.
    pub(crate) fn unseed(&self, gpu: &Gpu, fldk: &FieldKernels, m: &GpuMesh, t: &mut GpuScalarField) -> Result<()> {
        if self.layer.as_ref().is_some_and(|l| l.initial > 0.0) {
            field_ops::copy_field(gpu, fldk, &mut t.f, &self.written, m.n_cells)?;
        }
        Ok(())
    }

    /// (20.16j): what each cell is asked for, from what is owed, `alpha` as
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
                .arg(&number(Slot::DilationPerDt, 0, kpc_by_dt))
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
        let (share, r_dt) = (1.0 / to_go as Scalar, number(Slot::PerDt, 0, 1.0 / dt));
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

    /// (20.16a), (20.16b): the planes of `alpha`, then the links of every face,
    /// at the temperatures the step starts from. With §20.17's age and a
    /// `step`, the age goes with it first and the links conduct by it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn link(
        &mut self,
        gpu: &Gpu,
        fvk: &FvKernels,
        m: &GpuMesh,
        alpha: &GpuScalarField,
        grad: GradScheme,
        eps_n: Scalar,
        nut: Option<&DevBuf<Scalar>>,
        step: Option<LayerStep<'_>>,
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
        let layered = match (self.layer.as_mut(), step) {
            (Some(l), Some(s)) => {
                l.advance(gpu, m, alpha, &self.normal, s, &mut self.sums)?;
                l.look_far(gpu, m, &alpha.f, &self.normal, &self.th0)?;
                true
            }
            _ => false,
        };
        let (layer, nowhere) = (Label::from(layered), &self.dist);
        let (root, [a1, a2]) = self.layer.as_ref().filter(|_| layered).map_or((nowhere, [0.0; 2]), |l| (&l.root, l.root_a));
        // Read with a layer alone; without one any f64 buffer does.
        let energy = self.layer.as_ref().map_or(&self.none, |l| &l.energy);
        let (far, start) = self.layer.as_ref().filter(|_| layered).map_or((nowhere, nowhere), |l| (&l.far, &l.start));
        // SPEC-LIT 20.17: at the surface the molecular conductivity alone.
        let nut = nut.filter(|_| self.layer.is_none());
        let use_nut = Label::from(nut.is_some());
        let nut = nut.unwrap_or(&self.dist);
        let c = self.kinetic;
        // SPEC-LIT 20.21: in a closed tank the gas's layer has its own age.
        let own = self.layer.as_ref().and_then(|l| l.gas.as_ref()).map(|g| if layered { (&g.root, &g.start) } else { (nowhere, nowhere) });
        let (kind, h_i, flux, c_b) = (c.kind, c.h_i as Scalar, c.flux as Scalar, c.b as Scalar);
        if nif > 0 {
            let (o, il) = (&mut self.faces, nif as Label);
            unsafe {
                let mut b = gpu.stream().launch_builder(&self.links_k);
                b.arg(&mut o.side)
                    .arg(&mut o.s)
                    .arg(&mut o.a_p)
                    .arg(&mut o.a_n)
                    .arg(&mut o.across)
                    .arg(&mut o.area)
                    .arg(&mut o.reference)
                    .arg(&alpha.f)
                    .arg(&self.th0[0])
                    .arg(&self.th0[1])
                    .arg(&self.normal)
                    .arg(&self.dist)
                    .arg(nut)
                    .arg(&m.c)
                    .arg(&m.sf)
                    .arg(&m.weights)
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
                    .arg(&c_b)
                    .arg(&self.t_sat)
                    .arg(&layer)
                    .arg(root)
                    .arg(&a1)
                    .arg(&a2)
                    .arg(far)
                    .arg(start)
                    .arg(energy)
                    .arg(&il);
                if let Some((root, start)) = own {
                    b.arg(root).arg(start);
                }
                b.launch(cfg_for(nif))?;
            }
        }
        if nbf > 0 {
            let (o, bl) = (&mut self.b_faces, nbf as Label);
            unsafe {
                let mut b = gpu.stream().launch_builder(&self.links_boundary_k);
                b.arg(&mut o.side)
                    .arg(&mut o.s)
                    .arg(&mut o.a_p)
                    .arg(&mut o.a_n)
                    .arg(&mut o.across)
                    .arg(&mut o.area)
                    .arg(&mut o.reference)
                    .arg(&alpha.f)
                    .arg(&self.th0[0])
                    .arg(&self.th0[1])
                    .arg(&self.normal)
                    .arg(&self.dist)
                    .arg(nut)
                    .arg(&m.c)
                    .arg(&m.b_sf)
                    .arg(&m.b_cf)
                    .arg(&m.b_weights)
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
                    .arg(&c_b)
                    .arg(&self.t_sat)
                    .arg(&layer)
                    .arg(root)
                    .arg(&a1)
                    .arg(&a2)
                    .arg(far)
                    .arg(start)
                    .arg(energy)
                    .arg(&bl);
                if let Some((root, start)) = own {
                    b.arg(root).arg(start);
                }
                b.launch(cfg_for(nbf))?;
            }
        }
        Ok(())
    }

    /// `T - T_sat` of the boundary's reference values, which stand in for
    /// `T`'s own while the phases are solved. `phase` counts in a closed tank
    /// alone, whose gas has a zero of its own.
    pub(crate) fn shift_boundary(&mut self, gpu: &Gpu, m: &GpuMesh, t: &GpuScalarField, phase: usize) -> Result<()> {
        let nbf = m.n_boundary_faces;
        if nbf == 0 {
            return Ok(());
        }
        let (nl, gas) = (nbf as Label, phase as Label);
        unsafe {
            let mut b = gpu.stream().launch_builder(&self.shift_k);
            b.arg(&mut self.th_ref).arg(&t.ref_value).arg(&self.t_sat).arg(&nl);
            if self.gas.is_some() {
                b.arg(&gas);
            }
            b.launch(cfg_for(nbf))?;
        }
        Ok(())
    }

    /// (20.16g): the mixture's `T` in the cells; the caller evaluates the
    /// faces.
    pub(crate) fn write(&mut self, gpu: &Gpu, m: &GpuMesh, t: &mut GpuScalarField) -> Result<()> {
        let n = m.n_cells;
        let nl = n as Label;
        unsafe {
            gpu.stream()
                .launch_builder(&self.write_k)
                .arg(&mut t.f)
                .arg(&mut self.written)
                .arg(&self.th[0])
                .arg(&self.th[1])
                .arg(&self.rc[0])
                .arg(&self.rc[1])
                .arg(&self.t_sat)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }

    /// (20.16c) to (20.16e) for `phase`, 0 the liquid and 1 the gas: its
    /// conduction, its ties and, from [`Self::flux`], the limited part of its
    /// convection and what it carries out of its minority cells through the
    /// patches, which leaves the flux for [`Self::rows`]. `mdot` is the step's, + for condensation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn phase_faces(
        &mut self,
        gpu: &Gpu,
        m: &GpuMesh,
        phase: usize,
        alpha: &GpuScalarField,
        mdot: &DevBuf<Scalar>,
        nut: Option<&GpuScalarField>,
        dt: Scalar,
        rho_cp: Scalar,
    ) -> Result<()> {
        let (nif, nbf) = (m.n_internal_faces, m.n_boundary_faces);
        let (il, bl, all) = (nif as Label, nbf as Label, (nif + nbf) as Label);
        let (cp, k, t) = (self.cp[phase], self.k[phase], self.kt[phase]);
        let (gas, use_nut) = (phase as Label, Label::from(nut.is_some()));
        if nif > 0 {
            unsafe {
                gpu.stream()
                    .launch_builder(&self.conduction_k)
                    .arg(&mut self.k_mag_sf.f)
                    .arg(&mut self.tie.f)
                    .arg(&alpha.f)
                    .arg(nut.map_or(&self.dist, |n| &n.f))
                    .arg(mdot)
                    .arg(&m.v)
                    .arg(&m.mag_sf)
                    .arg(&m.weights)
                    .arg(&m.delta_coeffs)
                    .arg(&m.owner)
                    .arg(&m.neighbour)
                    .arg(&cp)
                    .arg(&k)
                    .arg(&t)
                    .arg(&use_nut)
                    .arg(&gas)
                    .arg(&il)
                    .launch(cfg_for(nif))?;
            }
        }
        if nbf > 0 {
            unsafe {
                gpu.stream()
                    .launch_builder(&self.conduction_boundary_k)
                    .arg(&mut self.k_mag_sf.bf)
                    .arg(&mut self.tie.bf)
                    .arg(&mut self.flux.bf)
                    .arg(&mut self.b_out)
                    .arg(&alpha.f)
                    .arg(nut.map_or(&self.dist, |n| &n.bf))
                    .arg(mdot)
                    .arg(&m.v)
                    .arg(&m.b_mag_sf)
                    .arg(&m.b_delta_coeffs)
                    .arg(&m.b_face_cells)
                    .arg(&m.b_nbr_cell)
                    .arg(&cp)
                    .arg(&k)
                    .arg(&t)
                    .arg(&use_nut)
                    .arg(&gas)
                    .arg(&bl)
                    .launch(cfg_for(nbf))?;
            }
        }
        if nif + nbf > 0 {
            let dt_by_rc = number(Slot::DtPerHeat, phase, dt / rho_cp);
            unsafe {
                gpu.stream()
                    .launch_builder(&self.limited_k)
                    .arg(&mut self.corr)
                    .arg(&self.flux.f)
                    .arg(&self.flux.bf)
                    .arg(&self.th0[phase])
                    .arg(&alpha.f0)
                    .arg(&self.faces0.side)
                    .arg(&self.faces0.s)
                    .arg(&self.b_faces0.side)
                    .arg(&self.b_faces0.s)
                    .arg(&self.len)
                    .arg(&self.b_len)
                    .arg(&self.opp)
                    .arg(&self.b_opp)
                    .arg(&m.weights)
                    .arg(&m.b_weights)
                    .arg(&m.mag_sf)
                    .arg(&m.b_mag_sf)
                    .arg(&m.v)
                    .arg(&m.owner)
                    .arg(&m.neighbour)
                    .arg(&m.b_face_cells)
                    .arg(&m.b_nbr_cell)
                    .arg(&m.b_nbr_face)
                    .arg(&dt_by_rc)
                    .arg(&gas)
                    .arg(&il)
                    .arg(&all)
                    .launch(cfg_for(nif + nbf))?;
            }
        }
        Ok(())
    }

    /// (20.16f): the interface's part of every row of `phase` and its limited
    /// fluxes, on the whole matrix, its boundary folded in. The liquid's solve
    /// sees the gas of the step's start, the gas's the liquid just solved.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rows(
        &mut self,
        gpu: &Gpu,
        m: &GpuMesh,
        phase: usize,
        alpha: &DevBuf<Scalar>,
        mdot: &DevBuf<Scalar>,
        a: &mut GpuLduMatrix,
        rc_by_dt: Scalar,
    ) -> Result<()> {
        let n = m.n_cells;
        let (nl, il, gas) = (n as Label, m.n_internal_faces as Label, phase as Label);
        let other = if phase == 0 { &self.th0[1] } else { &self.th[0] };
        let rc_by_dt = number(Slot::HeatPerDt, phase, rc_by_dt);
        // Under this share of a full cell a row is only what rounding left.
        let none = 50.0 * Scalar::EPSILON;
        let (f, b) = (&self.faces, &self.b_faces);
        unsafe {
            gpu.stream()
                .launch_builder(&self.rows_k)
                .arg(&mut a.diag)
                .arg(&mut a.source)
                .arg(&mut self.gives[phase])
                .arg(mdot)
                .arg(alpha)
                .arg(other)
                .arg(&self.corr)
                .arg(&self.b_out)
                .arg(&f.a_p)
                .arg(&f.a_n)
                .arg(&f.across)
                .arg(&f.reference)
                .arg(&b.a_p)
                .arg(&b.across)
                .arg(&b.reference)
                .arg(&m.v)
                .arg(&m.owner)
                .arg(&m.neighbour)
                .arg(&m.b_nbr_cell)
                .arg(&m.cf_offset)
                .arg(&m.cf_face)
                .arg(&m.cf_own)
                .arg(&m.bcf_offset)
                .arg(&m.bcf_face)
                .arg(&self.cp[phase])
                .arg(&rc_by_dt)
                .arg(&none)
                .arg(&gas)
                .arg(&il)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }

    /// (20.16h): what the two solves gave the interface, owed to the next
    /// step; then, with a kinetic resistance, the liquid is settled with the
    /// gas for the heat that passed between them.
    pub(crate) fn find(&mut self, gpu: &Gpu, m: &GpuMesh, alpha: &DevBuf<Scalar>, dt: Scalar) -> Result<()> {
        let n = m.n_cells;
        let nl = n as Label;
        let (by, dt) = (number(Slot::DtPerLatent, 0, dt / self.latent), number(Slot::Dt, 0, dt));
        let (f, b) = (&self.faces, &self.b_faces);
        unsafe {
            gpu.stream()
                .launch_builder(&self.found_k)
                .arg(&mut self.pend)
                .arg(&mut self.found)
                .arg(&self.left)
                .arg(&self.th[0])
                .arg(&self.th[1])
                .arg(&self.gives[0])
                .arg(&self.gives[1])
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
        if self.kinetic.kind == 0 {
            return Ok(());
        }
        let [liquid, gas] = &mut self.th;
        unsafe {
            gpu.stream()
                .launch_builder(&self.settle_k)
                .arg(liquid)
                .arg(&*gas)
                .arg(&self.th0[1])
                .arg(&self.rc[0])
                .arg(&m.v)
                .arg(alpha)
                .arg(&f.across)
                .arg(&b.across)
                .arg(&m.owner)
                .arg(&m.neighbour)
                .arg(&m.b_nbr_cell)
                .arg(&m.cf_offset)
                .arg(&m.cf_face)
                .arg(&m.cf_own)
                .arg(&m.bcf_offset)
                .arg(&m.bcf_face)
                .arg(&dt)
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
    /// The end of a step: its two sums, of `applied`, `V mdot` per cell, + for
    /// condensation, and of the heat found.
    pub(crate) fn sum_step(
        &self,
        gpu: &Gpu,
        k: &SolverKernels,
        ws: &mut SolverWorkspace,
        applied: &DevBuf<Scalar>,
        n: usize,
        out: &mut Gather,
    ) -> Result<()> {
        out.sum(gpu, k, ws, applied, n, Gather::HEAT)?;
        out.sum(gpu, k, ws, &self.found, n, Gather::HEAT + 1)
    }

    /// The ledger's two totals from them.
    pub(crate) fn close_step(&mut self, v: &[f64; Gather::LEN], dt: Scalar) {
        self.evaporated_mass -= f64::from(dt) * v[Gather::HEAT];
        self.heat_mass += v[Gather::HEAT + 1];
    }

    /// The sums of [`Self::measured`] of the last solve; writes nothing a step
    /// reads.
    pub(crate) fn measure(
        &mut self,
        gpu: &Gpu,
        k: &SolverKernels,
        ws: &mut SolverWorkspace,
        m: &GpuMesh,
        alpha: &DevBuf<Scalar>,
        out: &mut Gather,
    ) -> Result<()> {
        let n = m.n_cells;
        let nl = n as Label;
        if let Some(g) = &self.gas {
            g.look(gpu)?;
        }
        let (f, b) = (&self.faces, &self.b_faces);
        let [ql, qv, area] = &mut self.sums;
        unsafe {
            gpu.stream()
                .launch_builder(&self.measure_k)
                .arg(&mut *ql)
                .arg(&mut *qv)
                .arg(&mut *area)
                .arg(&self.th[0])
                .arg(&self.th[1])
                .arg(&self.gives[0])
                .arg(&self.gives[1])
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
        let at = Gather::HEAT + 2;
        out.sum(gpu, k, ws, &self.pend, n, at)?;
        out.sum(gpu, k, ws, ql, n, at + 1)?;
        out.sum(gpu, k, ws, qv, n, at + 2)?;
        out.sum(gpu, k, ws, area, n, at + 3)?;
        if let Some(l) = self.layer.as_mut() {
            l.by_root(gpu, ql, area, n)?;
            out.sum(gpu, k, ws, ql, n, at + 4)?;
            out.copy(gpu, &l.energy, at + 6)?;
        }
        unsafe {
            gpu.stream()
                .launch_builder(&self.liquid_heat_k)
                .arg(&mut *ql)
                .arg(alpha)
                .arg(&self.th[0])
                .arg(&m.v)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        if let Some(g) = &self.gas {
            g.look(gpu)?;
        }
        out.sum(gpu, k, ws, ql, n, at + 5)
    }

    /// [`HeatMeasure`] from the sums and the ledger, `liquid` the liquid's
    /// volume, m^3.
    pub(crate) fn measured(&self, v: &[f64; Gather::LEN], liquid: f64) -> HeatMeasure {
        let [pending_mass, liquid_heat, vapour_heat, area, by_root, superheat]: [f64; 6] =
            std::array::from_fn(|i| v[Gather::HEAT + 2 + i]);
        HeatMeasure {
            evaporated_mass: self.evaporated_mass,
            heat_mass: self.heat_mass,
            pending_mass,
            liquid_heat,
            vapour_heat,
            area,
            mean_superheat: if liquid > 0.0 { superheat / liquid } else { 0.0 },
            // A new surface has no age and an endless sum: 0.
            mean_age: self.layer.as_ref().filter(|_| area > 0.0).map(|_| (area / by_root).powi(2)),
            energy: self
                .layer
                .as_ref()
                .filter(|l| l.breaking)
                .map(|_| Energy::of(&std::array::from_fn(|i| v[Gather::HEAT + 8 + i]))),
        }
    }

    /// Of the steps each cell was the surface's in this run, all together, the
    /// share in which no liquid was near enough to give `b`; `None` without
    /// an age.
    pub(crate) fn still_share(&self, gpu: &Gpu, k: &SolverKernels, ws: &mut SolverWorkspace, n: usize) -> Result<Option<f64>> {
        let Some(l) = &self.layer else { return Ok(None) };
        let [seen, still] = l.counts();
        let seen = total(gpu, k, ws, seen, n)?;
        if seen == 0.0 && !l.strained() {
            return Ok(None);
        }
        Ok(Some(if seen > 0.0 { total(gpu, k, ws, still, n)? / seen } else { 0.0 }))
    }

    /// `T - T_sat` of the liquid and of the gas, from the last solve.
    pub(crate) fn superheat(&self) -> &[DevBuf<Scalar>; 2] {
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
    use crate::vof_interface_layer::twin as layer;
    pub use crate::vof_interface_gravity::twin::{crossing, Plane};
    use crate::DVec3;

    /// One side of a face by its layer ([`link`]).
    #[derive(Clone, Copy)]
    pub struct Law {
        pub w: f64,
        pub w0: f64,
        pub mean: f64,
        pub far: Option<f64>,
    }

    /// What [`links_by_age`] reads of the layer, per cell: the root of the age
    /// a step conducts by and at its start, (20.17i)'s temperature, and the
    /// liquid's and the gas's `T - T_sat`; and the roots of the diffusivities.
    pub struct Ages<'a> {
        pub root: &'a [f64],
        pub root0: &'a [f64],
        pub far: &'a [Option<f64>],
        pub th: [&'a [f64]; 2],
        pub root_a: [f64; 2],
    }

    /// One crossing face between `P` and `N`, `d` apart: the liquid fraction,
    /// and `T - T_sat` and conductivity of the phase of each (20.16a), (20.16b),
    /// (20.16i). `w`: (20.17b)'s `sqrt(a tau)` of the phase of each, and what
    /// (20.17j) reads of it, `sqrt(a tau)` at the step's start, the mean of the
    /// side and the temperature far from the surface.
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
        w: Option<[Law; 2]>,
    ) -> Link {
        let Some((mut s, n)) = crossing(alpha[0], alpha[1], planes[0], planes[1], d) else {
            return Link::default();
        };
        let bare = |p: &Plane| p.n.dot(d).abs() <= 1e-6 * d.mag();
        if bare(planes[0]) && bare(planes[1]) {
            s = at_face;
        }
        let liquid = alpha[0] >= 0.5;
        let cos = n.dot(d).abs() / d.mag();
        let g = |k: f64, s: f64, w: Option<Law>| {
            let l = (s + 0.5) * d.mag();
            let part = w.map_or(2.0 / l, |w| layer::cut(l, cos, w.w0, w.mean, w.far) / layer::distance(l, cos, w.w));
            k * s_f.mag() * part
        };
        let (gp, gn) = (g(k[0], s, w.map(|w| w[0])), g(k[1], 1.0 - s, w.map(|w| w[1])));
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
        links_by_age(hm, alpha, planes, k, th, c, t_sat, None)
    }

    /// [`links`] by (20.17b) and (20.17j), where the layer is given.
    #[allow(clippy::too_many_arguments)]
    pub fn links_by_age(
        hm: &HostMesh,
        alpha: &[f64],
        planes: &[Plane],
        k: &[f64],
        th: &[f64],
        c: &KineticConstants,
        t_sat: f64,
        age: Option<Ages<'_>>,
    ) -> [Vec<Link>; 2] {
        let x = hm.geom64();
        let one = |p: usize, n: usize, d: DVec3, s: DVec3, at: f64| {
            let liquid = alpha[p] >= 0.5;
            let w = age.as_ref().map(|q| {
                let l = if liquid { p } else { n };
                [p, n].map(|c| {
                    // The phase of that side, and what each of the two cells holds of it.
                    let i = usize::from(alpha[c] < 0.5);
                    let v = [p, n].map(|c| if i == 0 { alpha[c] } else { 1.0 - alpha[c] });
                    let (a, th) = (q.root_a[i], q.th[i]);
                    let mean = (v[0] * th[p] + v[1] * th[n]) / (v[0] + v[1]);
                    Law { w: a * q.root[l], w0: a * q.root0[l], mean, far: q.far[c] }
                })
            });
            link([alpha[p], alpha[n]], [&planes[p], &planes[n]], d, s, at, [k[p], k[n]], [th[p], th[n]], c, t_sat, w)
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

    /// (20.16f): `cp m` of the liquid and of the gas, W/K, on the cells that
    /// hold less than half of the phase and touch none that holds more; `m`,
    /// kg/s, is what a cell evaporates.
    pub fn gives(hm: &HostMesh, alpha: &[f64], m: &[f64], cp: [f64; 2]) -> [Vec<f64>; 2] {
        let liquid = |c: usize| alpha[c] >= 0.5;
        // Has the cell a liquid, a gas neighbour?
        let mut near = vec![[false; 2]; hm.n_cells];
        for f in 0..hm.n_internal_faces {
            let (p, n) = (hm.owner[f] as usize, hm.neighbour[f] as usize);
            near[p][usize::from(!liquid(n))] = true;
            near[n][usize::from(!liquid(p))] = true;
        }
        for i in 0..hm.n_boundary_faces {
            if let Ok(n) = usize::try_from(hm.b_nbr_cell[i]) {
                near[hm.b_face_cells[i] as usize][usize::from(!liquid(n))] = true;
            }
        }
        let of = |k: usize, sign: f64| {
            (0..hm.n_cells)
                .map(|c| if liquid(c) == (k == 0) || near[c][k] { 0.0 } else { cp[k] * (sign * m[c]).max(0.0) })
                .collect()
        };
        [of(0, 1.0), of(1, -1.0)]
    }

    /// (20.16h): what a liquid cell's `T - T_sat` gains after the two solves,
    /// `gas` now and at the step's start; `rc` its `alpha rho cp`.
    pub fn settled(hm: &HostMesh, l: &[Vec<Link>; 2], gas: [&[f64]; 2], rc: &[f64], dt: f64) -> Vec<f64> {
        let v = hm.geom64().v;
        faces(hm, l)
            .iter()
            .enumerate()
            .map(|(c, fs)| {
                let liquid = fs.iter().filter(|(k, own, _)| (k.side > 0) == *own);
                liquid.map(|&(k, _, o)| k.across * (gas[0][o] - gas[1][o])).sum::<f64>() * dt / (rc[c] * v[c]).max(1e-300)
            })
            .collect()
    }

    /// (20.16h): the mass each cell finds in `dt`, from `T - T_sat` of the
    /// liquid, before it is [`settled`], and of the gas and from [`gives`].
    pub fn found(
        hm: &HostMesh,
        l: &[Vec<Link>; 2],
        th: [&[f64]; 2],
        gives: &[Vec<f64>; 2],
        dt_by_l: f64,
    ) -> Vec<f64> {
        faces(hm, l)
            .iter()
            .enumerate()
            .map(|(c, fs)| {
                let crossed: f64 = fs
                    .iter()
                    .map(|&(k, own, other)| {
                        let (p, n) = if own { (c, other) } else { (other, c) };
                        let ((x, a), (y, b)) = if k.side > 0 { ((p, k.a_p), (n, k.a_n)) } else { ((n, k.a_n), (p, k.a_p)) };
                        let q = a * (th[0][x] - k.reference) + b * (th[1][y] - k.reference);
                        let liquid = (k.side > 0) == own;
                        if (q > 0.0) != liquid {
                            q * dt_by_l
                        } else {
                            0.0
                        }
                    })
                    .sum();
                crossed + (gives[0][c] * th[0][c] + gives[1][c] * th[1][c]) * dt_by_l
            })
            .collect()
    }

    /// (20.16j): what each cell is asked for out of what is owed.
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
