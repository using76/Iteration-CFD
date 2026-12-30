// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The thermal layer of an evaporating surface as a law with an age (SLO-06,
//! SPEC-LIT §20.17): `InterfaceHeatCoeffs/layer age`.
//!
//! The layer under a surface strained at the rate `b` keeps the profile
//! `erf(z/(2 sqrt(a tau)))` with `d tau/dt = 1 - 2 b tau`. This module holds
//! the case's choice, the device state of the age and of the fluids' energy,
//! whose loss tells a surface that breaks, with their launches
//! (`cuda/vof_interface_layer.cu`), the layer an `initialAge` starts with, and
//! an f64 host twin. [`crate::vof_interface_heat`] owns the state and conducts
//! by it.
//!
//! Written from:
//!   ofgpu `SPEC-LIT.md` §20.17, which derives every expression here, §20.15
//!     and §20.16
//!   J. C. Lamont, D. S. Scott, *AIChE J.* 16 (1970) 513 - cited, NOT read
//! No GPL-licensed source was consulted.

use cudarc::driver::{CudaFunction, DevicePtr, PushKernelArg};

use crate::device::{cfg_for, DevBuf, Gpu, KernelSet};
use crate::error::{Error, Result};
use crate::field::{GpuScalarField, GpuSurfaceScalarField, GpuVectorField};
use crate::mesh::GpuMesh;
use crate::solver::{self, SolverKernels, SolverWorkspace};
use crate::step_graph::{number, number64, Slot};
use crate::tank_motion::FrameState;
use crate::vof::VofProperties;
use crate::vof_buoyancy::Buoyancy;
use crate::vof_gas_space::GasAge;
use crate::{DVec3, Label, Scalar, Vec3};

/// No wave whose steepness `k a` is less than this times `tanh(k d)` is taken
/// to break (SPEC-LIT 20.17): half of 0.055, the least steepness at which the
/// dominant waves of lakes and seas were seen to break (Banner, Babanin and
/// Young, J. Phys. Oceanogr. 30 (2000) 3145). `ofgpu-ultrafast`'s of the same
/// name, whose THEORY.md 9.4 says where it was read. Not to be fitted.
pub const UNBROKEN: f64 = 0.0275;

/// `InterfaceHeatCoeffs/layer`: how the surface's thermal layer is found.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum SurfaceLayer {
    /// By the cells (SPEC-LIT 20.16).
    #[default]
    Resolved,
    /// By its law (SPEC-LIT 20.17); `initial` its age at a first start, s.
    /// `renewal` is `None` where the case states none: [`Self::settled`].
    Age { initial: Scalar, strain: Strain, renewal: Option<Renewal> },
}

/// `InterfaceHeatCoeffs/strain`: the strain the velocity on the cells has.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Strain {
    /// Left out: a wave gives back what it strains.
    #[default]
    None,
    /// (20.17e), with the budget (20.17h) on what it gains.
    Resolved,
}

/// `InterfaceHeatCoeffs/renewal`: what renews the surface below the mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Renewal {
    None,
    /// (20.17k), from the energy the liquid and the gas lose.
    Breaking,
}

impl Strain {
    pub const MENU: [&'static str; 2] = ["none", "resolved"];

    pub fn named(word: &str) -> Option<Self> {
        [Self::None, Self::Resolved].into_iter().zip(Self::MENU).find(|(_, w)| *w == word).map(|(s, _)| s)
    }

    pub fn name(self) -> &'static str {
        Self::MENU[self as usize]
    }
}

impl Renewal {
    pub const MENU: [&'static str; 2] = ["none", "breaking"];

    pub fn named(word: &str) -> Option<Self> {
        [Self::None, Self::Breaking].into_iter().zip(Self::MENU).find(|(_, w)| *w == word).map(|(s, _)| s)
    }

    pub fn name(self) -> &'static str {
        Self::MENU[self as usize]
    }
}

impl SurfaceLayer {
    /// The case spellings.
    pub const MENU: [&'static str; 2] = ["none", "age"];

    /// The choice with its `renewal` settled for a run of `props`, with a
    /// turbulence closure or without: `breaking` unless the case states
    /// another, or `none`, with what to tell the user, where that cannot be.
    /// There a stated `breaking` is an `Error::Config`.
    pub fn settled(self, props: &VofProperties, closure: bool) -> Result<(Self, Option<String>)> {
        let Self::Age { initial, strain, renewal } = self else { return Ok((self, None)) };
        let g = props.g;
        let able = g.x * g.x + g.y * g.y + g.z * g.z > 0.0 && props.mu1 > 0.0;
        let why = match (closure, able) {
            (true, _) => "with a turbulence closure the surface is renewed by the closure's own dissipation",
            (false, false) => "\"breaking\", the default, needs gravity and a viscosity of the liquid",
            (false, true) => "",
        };
        if renewal == Some(Renewal::Breaking) && !why.is_empty() {
            return Err(Error::Config(format!(
                "InterfaceHeatCoeffs/renewal (JSONC vof.phaseChange.renewal): \"breaking\" cannot be here: {why}; \
                 state \"none\" or leave it out (SPEC-LIT 20.17)"
            )));
        }
        let note = (renewal.is_none() && !why.is_empty())
            .then(|| format!("InterfaceHeatCoeffs/renewal is \"none\" here: {why} (SPEC-LIT 20.17)"));
        let settled = renewal.unwrap_or(if why.is_empty() { Renewal::Breaking } else { Renewal::None });
        Ok((Self::Age { initial, strain, renewal: Some(settled) }, note))
    }
}

/// What a closure knows of the dissipation `eps`, m^2/s^3.
pub enum Dissipation<'a> {
    Epsilon(&'a DevBuf<Scalar>),
    /// `eps = 0.09 k omega`.
    Omega { k: &'a DevBuf<Scalar>, omega: &'a DevBuf<Scalar> },
}

/// What a step gives the age: its length, the fields it has moved the liquid
/// with, the velocity it started from and whether it carries an eddy viscosity.
pub(crate) struct LayerStep<'a> {
    pub dt: Scalar,
    pub alpha_phi: &'a GpuSurfaceScalarField,
    pub u: &'a GpuVectorField,
    pub turbulent: bool,
    pub sum: (&'a SolverKernels, &'a mut SolverWorkspace),
}

/// What the liquid and the gas lose of their mechanical energy, per kg of the
/// liquid, and what of that is breaking (SPEC-LIT 20.17), after a step.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Energy {
    /// Means over a natural period: the loss, W/kg, and the kinetic energy,
    /// J/kg.
    pub loss: f64,
    pub kinetic: f64,
    /// s since the first start.
    pub time: f64,
    /// All that was lost since, J/kg, and how long the surface broke, s.
    pub lost: f64,
    pub broke: f64,
    /// The part of `loss` that is breaking, W/kg.
    pub breaking: f64,
    /// `b_t`, 1/s, of the step to come.
    pub renewal: f64,
    /// The share of the surface that passed heat in the last step.
    pub share: f64,
    /// Of the liquid at rest at the first start: its first natural frequency,
    /// 1/s (0: it has none), and its surface, m^2.
    pub mode: f64,
    pub level: f64,
    /// The mean kinetic energy of the liquid alone, J/kg, and [`unbroken`].
    pub liquid: f64,
    pub unbroken: f64,
}

impl Energy {
    /// Numbers of a checkpoint.
    pub const LEN: usize = 12;

    /// In the order of `cuda/vof_interface_layer.cu`.
    pub fn numbers(&self) -> [f64; Self::LEN] {
        [
            self.loss, self.kinetic, self.time, self.lost, self.broke, self.breaking, self.renewal, self.share, self.mode,
            self.level, self.liquid, self.unbroken,
        ]
    }

    pub fn of(v: &[f64; Self::LEN]) -> Self {
        let [loss, kinetic, time, lost, broke, breaking, renewal, share, mode, level, liquid, unbroken] = *v;
        Self { loss, kinetic, time, lost, broke, breaking, renewal, share, mode, level, liquid, unbroken }
    }
}

/// The first natural frequency, 1/s, along the longest horizontal side, and the
/// surface, m^2, of `volume` of liquid at rest in cells of centres `c`, boxes
/// `w` and volumes `v` under the gravity `g`: `w^2 = g k tanh(k h)`, `k = pi/L`,
/// `L` the longest side of the level where the liquid ends and `h` its volume
/// over that level's area. A side one cell wide has no wave. Zeros without a
/// level or a wave.
pub fn at_rest(c: &[DVec3], w: &[DVec3], v: &[f64], g: DVec3, volume: f64) -> (f64, f64) {
    let of = |a: DVec3, i: usize| [a.x, a.y, a.z][i];
    let size = g.mag();
    let up = (0..3).fold(0, |m, i| if of(g, i).abs() > of(g, m).abs() { i } else { m });
    // Heights against gravity.
    let sign = -of(g, up).signum();
    let cells: Vec<(f64, f64, f64)> = (0..v.len())
        .filter(|&i| of(w[i], up) > 0.0)
        .map(|i| (sign * of(c[i], up) - 0.5 * of(w[i], up), of(w[i], up), v[i]))
        .collect();
    let below = |z: f64| cells.iter().map(|(lo, h, v)| v * ((z - lo) / h).clamp(0.0, 1.0)).sum::<f64>();
    let (lo, hi) = cells.iter().fold((f64::MAX, f64::MIN), |(a, b), (lo, h, _)| (a.min(*lo), b.max(lo + h)));
    if !(size > 0.0 && volume > 0.0 && volume < below(hi) * (1.0 - 1e-6)) {
        return (0.0, 0.0);
    }
    let (mut a, mut b) = (lo, hi);
    for _ in 0..100 {
        let mid = 0.5 * (a + b);
        if below(mid) < volume {
            a = mid;
        } else {
            b = mid;
        }
    }
    // The cells the level lies in, the lower ones where it is between two rows.
    // A row's heights differ by their rounding, in `single` by 1e-7 of the tank's.
    let at = |i: usize| {
        let h = of(w[i], up);
        let z = b - (sign * of(c[i], up) - 0.5 * h);
        h > 0.0 && z > 1e-3 * h && z <= (1.0 + 1e-3) * h
    };
    let here: Vec<usize> = (0..v.len()).filter(|&i| at(i)).collect();
    let area = here.iter().map(|&i| v[i] / of(w[i], up)).sum::<f64>();
    let long = (0..3)
        .filter(|&d| d != up)
        .map(|d| {
            let (lo, hi, wide) = here.iter().fold((f64::MAX, f64::MIN, 0.0f64), |(a, b, m), &i| {
                let (x, h) = (of(c[i], d), of(w[i], d));
                (a.min(x - 0.5 * h), b.max(x + 0.5 * h), m.max(h))
            });
            if hi - lo > 1.5 * wide { hi - lo } else { 0.0 }
        })
        .fold(0.0, f64::max);
    if !(area > 0.0 && long > 0.0) {
        return (0.0, 0.0);
    }
    let k = std::f64::consts::PI / long;
    ((size * k * (k * volume / area).tanh()).sqrt(), area * size / of(g, up).abs())
}

/// Twice the kinetic energy, m^2/s^2, per kg of the liquid and in the mean of
/// time, of the lowest standing wave that is taken to break: `g a^2/(4 d)`, `k a =
/// UNBROKEN tanh(k d)`, `d` the `volume` over the `level` of [`at_rest`] and `k`
/// that of its `mode`. 0 without a wave.
pub fn unbroken(mode: f64, level: f64, volume: f64, g: f64) -> f64 {
    if !(mode > 0.0 && level > 0.0 && g > 0.0) {
        return 0.0;
    }
    let depth = volume / level;
    // x tanh x = y, x = k d.
    let y = mode * mode * depth / g;
    let (mut lo, mut hi) = (0.0, y + y.sqrt());
    for _ in 0..60 {
        let x = 0.5 * (lo + hi);
        if x * x.tanh() < y {
            lo = x;
        } else {
            hi = x;
        }
    }
    let a = UNBROKEN * hi.tanh() * depth / hi;
    g * a * a / (4.0 * depth)
}

/// Parts of a step the age is carried in, at most.
const MOST_ROUNDS: Scalar = 16.0;

/// Those of a step of Courant number `co`.
pub(crate) fn rounds(co: Scalar) -> Label {
    co.ceil().clamp(1.0, MOST_ROUNDS) as Label
}

/// Volume, kinetic energy and power, at a step's start and its end; the work.
const ENERGY_SUMS: usize = 8;

/// §20.17's state. `cuda/vof_interface_layer.cu`'s header says what an age
/// below 0 is.
pub(crate) struct Layer {
    /// s, at a first start.
    pub initial: Scalar,
    /// The root of the diffusivity of the liquid and of the gas.
    pub root_a: [Scalar; 2],
    /// The liquid's, m^2/s.
    nu: Scalar,
    /// The gas's density over the liquid's.
    thin: f64,
    /// 1 with the strain of the cells' velocity.
    resolved: Label,
    /// Whether a surface that breaks is renewed.
    pub breaking: bool,

    carry_k: CudaFunction,
    surface_k: CudaFunction,
    spread_k: CudaFunction,
    turbulent_k: CudaFunction,
    budget_k: CudaFunction,
    grant_k: CudaFunction,
    by_root_k: CudaFunction,
    far_k: CudaFunction,
    offset_k: CudaFunction,
    energy_k: CudaFunction,
    breaking_k: CudaFunction,

    /// The age now and at the step's start.
    pub age: DevBuf<Scalar>,
    pub age0: DevBuf<Scalar>,
    tmp: DevBuf<Scalar>,
    /// `(sqrt(tau0) + sqrt(tau1))/2` over the last step, and `b`, on the
    /// surface's cells.
    pub root: DevBuf<Scalar>,
    /// The root of the age at the step's start.
    pub start: DevBuf<Scalar>,
    pub strain: DevBuf<Scalar>,
    /// (20.17i), of the cells with a crossing face.
    pub far: DevBuf<Scalar>,
    turbulent: DevBuf<Scalar>,
    /// `turbulent` is that of the step to come.
    told: bool,
    /// The steps each cell was the surface's, and those of them without
    /// liquid near enough to give `b`.
    seen: DevBuf<Scalar>,
    still: DevBuf<Scalar>,
    /// [`Energy`]; zeros and a share of 1 without the renewal.
    pub energy: DevBuf<f64>,
    parts: DevBuf<f64>,
    /// What the liquid of each cell weighs off the cell's centre, m^4, at the
    /// step's start and at its end; empty without the renewal.
    offset: [DevBuf<Vec3>; 2],
    /// The liquid at rest is found.
    at_rest: bool,
    /// What `sum A sqrt(tau)` may be, m^2 s^(1/2): its start and what
    /// conduction has added since; now and at the step's start. Below 0: not
    /// known yet.
    budget: DevBuf<f64>,
    budget0: DevBuf<f64>,
    /// The sums of a step over the surface, and the part of the gain granted.
    sums: [DevBuf<Scalar>; 3],
    whole: DevBuf<Scalar>,
    part: DevBuf<Scalar>,
    /// Into how many parts the carrying is cut, from the alpha solve's
    /// Courant number.
    rounds: Label,
    /// The gas's own age, in a closed tank alone (SPEC-LIT 20.21).
    pub gas: Option<GasAge>,
}

impl Layer {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        gpu: &Gpu,
        m: &GpuMesh,
        initial: Scalar,
        [strain, breaking]: [bool; 2],
        diffusivity: [Scalar; 2],
        nu: Scalar,
        thin: f64,
        closed: Option<&KernelSet>,
    ) -> Result<Self> {
        let open = if closed.is_none() { Some(KernelSet::new(gpu, crate::kernels::VOF_INTERFACE_LAYER)?) } else { None };
        let k = closed.or(open.as_ref()).expect("one of the two");
        let nl = m.n_local().max(1);
        let no = if breaking { nl } else { 1 };
        Ok(Self {
            initial,
            root_a: diffusivity.map(Scalar::sqrt),
            nu,
            thin,
            resolved: Label::from(strain),
            breaking,
            carry_k: k.func("vofIlCarry")?,
            surface_k: k.func("vofIlSurface")?,
            spread_k: k.func("vofIlSpread")?,
            turbulent_k: k.func("vofIlTurbulent")?,
            budget_k: k.func("vofIlBudget")?,
            grant_k: k.func("vofIlGrant")?,
            by_root_k: k.func("vofIlByRoot")?,
            far_k: k.func("vofIlFar")?,
            offset_k: k.func("vofIlOffset")?,
            energy_k: k.func("vofIlEnergy")?,
            breaking_k: k.func("vofIlBreaking")?,
            // The first step finds the surface; until then every cell knows
            // the age it would have there.
            age: gpu.upload(&vec![initial; nl])?,
            age0: gpu.upload(&vec![initial; nl])?,
            tmp: gpu.zeros(nl)?,
            root: gpu.zeros(nl)?,
            start: gpu.zeros(nl)?,
            strain: gpu.zeros(nl)?,
            far: gpu.zeros(nl)?,
            turbulent: gpu.zeros(nl)?,
            told: false,
            seen: gpu.zeros(nl)?,
            still: gpu.zeros(nl)?,
            energy: gpu.upload(&Energy { share: 1.0, ..Energy::default() }.numbers())?,
            parts: gpu.zeros(ENERGY_SUMS * solver::reduce_partitions(m.n_cells))?,
            offset: [gpu.zeros(no)?, gpu.zeros(no)?],
            at_rest: false,
            budget: gpu.upload(&[-1.0])?,
            budget0: gpu.upload(&[-1.0])?,
            sums: [gpu.zeros(1)?, gpu.zeros(1)?, gpu.zeros(1)?],
            whole: gpu.zeros(1)?,
            part: gpu.zeros(1)?,
            rounds: 1,
            gas: closed.map(|k| GasAge::new(gpu, k, nl, initial)).transpose()?,
        })
    }

    /// A step begins: what is now is its start.
    pub(crate) fn begin_step(&mut self) {
        std::mem::swap(&mut self.budget, &mut self.budget0);
    }

    /// The budget after the last step, for a checkpoint, and back.
    pub(crate) fn budget(&self, gpu: &Gpu) -> Result<f64> {
        Ok(gpu.download(&self.budget)?[0])
    }

    pub(crate) fn set_budget(&mut self, gpu: &Gpu, budget: f64) -> Result<()> {
        gpu.write(&mut self.budget, &[budget])
    }

    /// [`Energy`] for a checkpoint, and back.
    pub(crate) fn energy(&self, gpu: &Gpu) -> Result<Energy> {
        let v = gpu.download(&self.energy)?;
        Ok(Energy::of(&std::array::from_fn(|i| v[i])))
    }

    pub(crate) fn set_energy(&mut self, gpu: &Gpu, e: &Energy) -> Result<()> {
        self.at_rest = true;
        gpu.write(&mut self.energy, &e.numbers())
    }

    /// Whether [`Self::weigh`] still needs [`Self::set_energy`]'s last two.
    pub(crate) fn needs_rest(&self) -> bool {
        self.breaking && !self.at_rest
    }

    /// Where the liquid of each cell is, at a step's start or its `end`, from
    /// the planes of `alpha`. No-op without the renewal.
    pub(crate) fn place(
        &mut self,
        gpu: &Gpu,
        m: &GpuMesh,
        [alpha, v]: [&DevBuf<Scalar>; 2],
        [normal, width]: [&DevBuf<Vec3>; 2],
        end: bool,
    ) -> Result<()> {
        if !self.breaking || m.n_cells == 0 {
            return Ok(());
        }
        let nl = m.n_cells as Label;
        unsafe {
            gpu.stream()
                .launch_builder(&self.offset_k)
                .arg(&mut self.offset[usize::from(end)])
                .arg(alpha)
                .arg(normal)
                .arg(width)
                .arg(v)
                .arg(&nl)
                .launch(cfg_for(m.n_cells))?;
        }
        Ok(())
    }

    /// (20.17k): what the step that ends has taken from the fluids' energy,
    /// and from it `b_t` of the next. `frame` is what the step was solved in. No-op without the renewal.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn weigh(
        &mut self,
        gpu: &Gpu,
        m: &GpuMesh,
        alpha: &GpuScalarField,
        [alpha_phi, phi]: [&GpuSurfaceScalarField; 2],
        u: &GpuVectorField,
        frame: &FrameState,
        dt: Scalar,
        warm: Option<(&Buoyancy, [&[DevBuf<Scalar>; 2]; 2])>,
    ) -> Result<()> {
        if !self.breaking || m.n_cells == 0 {
            return Ok(());
        }
        let n = m.n_cells;
        let (nl, dt) = (n as Label, number64(Slot::Dt, 0, f64::from(dt)));
        let (cfg, parts) = solver::reduce_geometry(n);
        let np = parts as Label;
        let renew = 0.08 * std::f64::consts::PI / f64::from(self.nu).sqrt();
        let of = |at: Slot, v: DVec3| DVec3::new(number64(at, 0, v.x), number64(at, 1, v.y), number64(at, 2, v.z));
        let (f, c) = (of(Slot::Gravity, frame.g_eff), of(Slot::Centre, frame.centre));
        let (w, e) = (of(Slot::Omega, frame.omega), of(Slot::OmegaDot, frame.omega_dot));
        unsafe {
            gpu.stream()
                .launch_builder(&self.energy_k)
                .arg(&mut self.parts)
                .arg(&alpha.f0)
                .arg(&alpha.f)
                .arg(&u.f0)
                .arg(&u.f)
                .arg(&alpha_phi.f)
                .arg(&alpha_phi.bf)
                .arg(&phi.bf)
                .arg(&u.bf)
                .arg(&self.offset[0])
                .arg(&self.offset[1])
                .arg(&m.c)
                .arg(&m.v)
                .arg(&m.cf)
                .arg(&m.b_cf)
                .arg(&m.cf_offset)
                .arg(&m.cf_face)
                .arg(&m.cf_own)
                .arg(&m.bcf_offset)
                .arg(&m.bcf_face)
                .arg(&dt)
                .arg(&self.thin)
                .arg(&f.x)
                .arg(&f.y)
                .arg(&f.z)
                .arg(&c.x)
                .arg(&c.y)
                .arg(&c.z)
                .arg(&w.x)
                .arg(&w.y)
                .arg(&w.z)
                .arg(&e.x)
                .arg(&e.y)
                .arg(&e.z)
                .arg(&nl)
                .launch(cfg)?;
            if let Some((w, th)) = warm {
                w.work(gpu, m, &mut self.parts, alpha, th, u, frame, dt)?;
            }
            gpu.stream()
                .launch_builder(&self.breaking_k)
                .arg(&mut self.energy)
                .arg(&self.parts)
                .arg(&np)
                .arg(&dt)
                .arg(&renew)
                .launch(solver::one_block())?;
        }
        Ok(())
    }

    /// The alpha solve's Courant number over the whole step.
    pub(crate) fn note_courant(&mut self, co: Scalar) {
        self.rounds = rounds(co);
    }

    /// Where the age and the budget stand, of the two buffers each has.
    pub(crate) fn standing(&self, gpu: &Gpu) -> [u64; 2] {
        [self.age.device_ptr(gpu.stream()).0, self.budget.device_ptr(gpu.stream()).0]
    }

    /// A step went over the card without this module's host code: the buffers
    /// it changes about, changed about ([`Self::begin_step`],
    /// [`Self::advance`]).
    pub(crate) fn stepped_on_the_card(&mut self, co: Scalar) {
        self.begin_step();
        self.note_courant(co);
        // `rounds` exchanges carrying it, two spreading it and one after.
        if self.rounds % 2 == 0 {
            std::mem::swap(&mut self.age, &mut self.tmp);
        }
    }

    /// (20.17f), of the step to come.
    pub(crate) fn note_dissipation(&mut self, gpu: &Gpu, n: usize, eps: &Dissipation<'_>) -> Result<()> {
        let (e, k, omega) = match *eps {
            Dissipation::Epsilon(e) => (e, e, 0),
            Dissipation::Omega { k, omega } => (omega, k, 1 as Label),
        };
        let nl = n as Label;
        unsafe {
            gpu.stream()
                .launch_builder(&self.turbulent_k)
                .arg(&mut self.turbulent)
                .arg(e)
                .arg(k)
                .arg(&omega)
                .arg(&self.nu)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        self.told = true;
        Ok(())
    }

    /// Whether [`Self::note_dissipation`] was called since the last step.
    pub(crate) fn take_told(&mut self) -> bool {
        std::mem::take(&mut self.told)
    }

    /// (20.17c), (20.17d): from the age at the step's start the one at its
    /// end, on the surface's cells and two layers beside them. `normal` is of
    /// `alpha`'s planes; `sums` are three buffers of the cells to work in.
    pub(crate) fn advance(
        &mut self,
        gpu: &Gpu,
        m: &GpuMesh,
        alpha: &GpuScalarField,
        normal: &DevBuf<Vec3>,
        s: LayerStep<'_>,
        sums: &mut [DevBuf<Scalar>; 3],
    ) -> Result<()> {
        let n = m.n_cells;
        let nl = n as Label;
        let dt = number(Slot::Dt, 0, s.dt);
        for round in 1..=self.rounds {
            std::mem::swap(&mut self.tmp, &mut self.age);
            let from = if round == 1 { &self.age0 } else { &self.tmp };
            unsafe {
                gpu.stream()
                    .launch_builder(&self.carry_k)
                    .arg(&mut self.age)
                    .arg(from)
                    .arg(&alpha.f0)
                    .arg(&alpha.f)
                    .arg(&s.alpha_phi.f)
                    .arg(&s.alpha_phi.bf)
                    .arg(&m.v)
                    .arg(&m.owner)
                    .arg(&m.neighbour)
                    .arg(&m.b_nbr_cell)
                    .arg(&m.cf_offset)
                    .arg(&m.cf_face)
                    .arg(&m.cf_own)
                    .arg(&m.bcf_offset)
                    .arg(&m.bcf_face)
                    .arg(&dt)
                    .arg(&round)
                    .arg(&self.rounds)
                    .arg(&nl)
                    .launch(cfg_for(n))?;
            }
        }
        if let Some(g) = self.gas.as_mut() {
            g.carry(gpu, m, &self.carry_k, alpha, &s, self.rounds)?;
        }
        let turbulent = Label::from(s.turbulent);
        let [made, held, gain] = sums;
        unsafe {
            gpu.stream()
                .launch_builder(&self.surface_k)
                .arg(&mut self.tmp)
                .arg(&mut self.root)
                .arg(&mut self.start)
                .arg(&mut self.strain)
                .arg(&mut self.seen)
                .arg(&mut self.still)
                .arg(&mut *made)
                .arg(&mut *held)
                .arg(&mut *gain)
                .arg(&mut self.far)
                .arg(&self.energy)
                .arg(&self.age)
                .arg(&alpha.f)
                .arg(normal)
                .arg(&s.u.f)
                .arg(&s.u.bf)
                .arg(&s.alpha_phi.bf)
                .arg(&self.turbulent)
                .arg(&m.c)
                .arg(&m.v)
                .arg(&m.sf)
                .arg(&m.b_sf)
                .arg(&m.b_cf)
                .arg(&m.weights)
                .arg(&m.b_weights)
                .arg(&m.owner)
                .arg(&m.neighbour)
                .arg(&m.b_nbr_cell)
                .arg(&m.b_nbr_face)
                .arg(&m.cf_offset)
                .arg(&m.cf_face)
                .arg(&m.cf_own)
                .arg(&m.bcf_offset)
                .arg(&m.bcf_face)
                .arg(&dt)
                .arg(&self.resolved)
                .arg(&turbulent)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        let (solk, ws) = s.sum;
        for (one, of) in self.sums.iter_mut().zip([&*made, &*held, &*gain]) {
            solver::device_sum(gpu, solk, one, of, &mut ws.partials, n)?;
        }
        if self.breaking {
            // The cells' areas, in a buffer `look_far` fills later.
            solver::device_sum(gpu, solk, &mut self.whole, &self.far, &mut ws.partials, n)?;
        }
        let [made, held, gain] = &self.sums;
        unsafe {
            gpu.stream()
                .launch_builder(&self.budget_k)
                .arg(&mut self.budget)
                .arg(&mut self.part)
                .arg(&mut self.energy)
                .arg(&self.budget0)
                .arg(made)
                .arg(held)
                .arg(gain)
                .arg(&self.whole)
                .arg(&self.resolved)
                .launch(cfg_for(1))?;
            gpu.stream()
                .launch_builder(&self.grant_k)
                .arg(&mut self.tmp)
                .arg(&mut self.root)
                .arg(&self.age)
                .arg(&self.part)
                .arg(&dt)
                .arg(&self.resolved)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        if let Some(g) = self.gas.as_mut() {
            g.advance(gpu, m, &self.spread_k, [&self.tmp, &self.strain, &self.part], s.dt, self.resolved)?;
        }
        // tmp -> age -> tmp, and that is the age.
        for _ in 0..2 {
            unsafe {
                gpu.stream()
                    .launch_builder(&self.spread_k)
                    .arg(&mut self.age)
                    .arg(&self.tmp)
                    .arg(&m.mag_sf)
                    .arg(&m.b_mag_sf)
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
            std::mem::swap(&mut self.age, &mut self.tmp);
        }
        std::mem::swap(&mut self.age, &mut self.tmp);
        Ok(())
    }

    /// (20.17i): how far from saturation each phase is beyond the layer, from
    /// `th`, the liquid's and the gas's `T - T_sat`. After [`Self::advance`].
    pub(crate) fn look_far(
        &mut self,
        gpu: &Gpu,
        m: &GpuMesh,
        alpha: &DevBuf<Scalar>,
        normal: &DevBuf<Vec3>,
        th: &[DevBuf<Scalar>; 2],
    ) -> Result<()> {
        let nl = m.n_cells as Label;
        unsafe {
            let mut b = gpu.stream().launch_builder(&self.far_k);
            b.arg(&mut self.far)
                .arg(&th[0])
                .arg(&th[1])
                .arg(alpha)
                .arg(&self.age)
                .arg(normal)
                .arg(&m.c)
                .arg(&m.sf)
                .arg(&m.b_sf)
                .arg(&m.b_cf)
                .arg(&m.owner)
                .arg(&m.neighbour)
                .arg(&m.b_nbr_cell)
                .arg(&m.b_nbr_face)
                .arg(&m.cf_offset)
                .arg(&m.cf_face)
                .arg(&m.cf_own)
                .arg(&m.bcf_offset)
                .arg(&m.bcf_face)
                .arg(&self.root_a[0])
                .arg(&self.root_a[1])
                .arg(&nl);
            if let Some(g) = &self.gas {
                b.arg(&g.age);
            }
            b.launch(cfg_for(m.n_cells))?;
        }
        Ok(())
    }

    /// SPEC-LIT 20.21: both ages after the change of saturation the last step
    /// left, at a step's start, from the planes and the `th` it starts with. A
    /// no-op but in a closed tank.
    pub(crate) fn follow_pressure(
        &mut self,
        gpu: &Gpu,
        m: &GpuMesh,
        alpha: &DevBuf<Scalar>,
        normal: &DevBuf<Vec3>,
        th: &[DevBuf<Scalar>; 2],
    ) -> Result<()> {
        let Some(g) = self.gas.as_mut() else { return Ok(()) };
        g.begin();
        g.moved(gpu, m, [&mut self.age0, &mut self.root], alpha, normal, th, self.root_a)
    }

    /// `x = area/sqrt(tau)` of each cell.
    pub(crate) fn by_root(&self, gpu: &Gpu, x: &mut DevBuf<Scalar>, area: &DevBuf<Scalar>, n: usize) -> Result<()> {
        let nl = n as Label;
        unsafe {
            gpu.stream().launch_builder(&self.by_root_k).arg(x).arg(area).arg(&self.age).arg(&nl).launch(cfg_for(n))?;
        }
        Ok(())
    }

    /// Whether `b` is that of the cells' velocity.
    pub(crate) fn strained(&self) -> bool {
        self.resolved != 0
    }

    /// The counts of the run so far.
    pub(crate) fn counts(&self) -> [&DevBuf<Scalar>; 2] {
        [&self.seen, &self.still]
    }
}

/// What [`first_layer`] reads: the cells' centres, boxes, fractions and
/// planes, and the crossing faces.
pub(crate) struct FirstSurface {
    pub c: Vec<DVec3>,
    pub width: Vec<DVec3>,
    pub alpha: Vec<f64>,
    /// A cell, a point of the surface on a line from it, the normal there.
    pub points: Vec<(usize, DVec3, DVec3)>,
    /// Each internal face's two cells.
    pub pairs: Vec<[usize; 2]>,
}

/// SPEC-LIT 20.17: of the liquid's and of the gas's `T - T_sat` in each cell,
/// the share a layer of the given thicknesses `2 sqrt(a tau)` leaves: the mean
/// of the profile over the cell's depths on that side of the surface. The
/// surface nearest to a cell is handed on from neighbour to neighbour, as far
/// as the profile reaches. On the host, once, at a first start.
pub(crate) fn first_layer(g: &FirstSurface, thick: [f64; 2]) -> [Vec<f64>; 2] {
    let n = g.c.len();
    let mut around = vec![Vec::new(); n];
    for &[a, b] in &g.pairs {
        around[a].push(b);
        around[b].push(a);
    }
    let reach = 4.0 * thick[0].max(thick[1]);
    let mut nearest: Vec<Option<(f64, usize)>> = vec![None; n];
    let mut queue = std::collections::VecDeque::new();
    let far = |c: usize, p: usize| (g.c[c] - g.points[p].1).mag();
    for (p, &(c, ..)) in g.points.iter().enumerate() {
        let d = far(c, p);
        if nearest[c].is_none_or(|(least, _)| d < least) {
            nearest[c] = Some((d, p));
            queue.push_back(c);
        }
    }
    while let Some(c) = queue.pop_front() {
        let Some((d, p)) = nearest[c] else { continue };
        if d > reach + 2.0 * g.width[c].mag() {
            continue;
        }
        for &o in &around[c] {
            let d = far(o, p);
            if nearest[o].is_none_or(|(least, _)| d < least * (1.0 - 1e-9)) {
                nearest[o] = Some((d, p));
                queue.push_back(o);
            }
        }
    }
    let share = |phase: usize| {
        (0..n)
            .map(|c| {
                let Some((_, p)) = nearest[c] else { return 1.0 };
                let (_, x, normal) = g.points[p];
                let out = if phase == 0 { -1.0 } else { 1.0 };
                let depth = out * normal.dot(g.c[c] - x);
                let w = g.width[c];
                let part = |a: f64, b: f64| (a * b).powi(2);
                let half = 0.5 * (part(normal.x, w.x) + part(normal.y, w.y) + part(normal.z, w.z)).sqrt();
                let v = if phase == 0 { g.alpha[c] } else { 1.0 - g.alpha[c] };
                // A cut cell holds the phase from the surface as deep as its
                // own fraction says.
                if v < 1.0 - 1e-6 {
                    return twin::mean(0.0, 2.0 * half * v.max(0.0), thick[phase]);
                }
                twin::mean(depth - half, depth + half, thick[phase])
            })
            .collect()
    };
    [share(0), share(1)]
}

/// The f64 twin of `cuda/vof_interface_layer.cu` and of `ihLayer`.
pub mod twin {
    use crate::mesh::HostMesh;
    use crate::vof_interface_gravity::twin::{crossing, Plane};
    use crate::DVec3;

    /// `erf`, the all-positive series `2 x exp(-x^2)/sqrt(pi) sum
    /// (2 x^2)^n/(2 n + 1)!!`.
    pub fn erf(x: f64) -> f64 {
        if x.abs() > 6.0 {
            return x.signum();
        }
        let (mut term, mut sum, mut n) = (1.0f64, 1.0f64, 0.0);
        while term > 1e-18 * sum {
            n += 1.0;
            term *= 2.0 * x * x / (2.0 * n + 1.0);
            sum += term;
        }
        2.0 / std::f64::consts::PI.sqrt() * x * (-x * x).exp() * sum
    }

    /// (20.17j): the part of a side's conductance the far temperature leaves,
    /// `mean` that of the side's volume and `w0` its `sqrt(a tau)`, both at the
    /// step's start.
    pub fn cut(l: f64, c: f64, w0: f64, mean: f64, far: Option<f64>) -> f64 {
        let Some(far) = far.filter(|f| f * mean > 0.0) else { return 1.0 };
        let g = if w0 > 0.0 { distance(l, c, w0) * c / (std::f64::consts::PI.sqrt() * w0) } else { 1.0 };
        (g * far / mean).min(1.0)
    }

    /// (20.17b): the distance over which the mean of a layer `l` deep along
    /// the face's line conducts to the surface, `c = |n . e|`, `w = sqrt(a tau)`.
    pub fn distance(l: f64, c: f64, w: f64) -> f64 {
        let x = l * c / (2.0 * w);
        if x < 1.0 {
            // sum (-1)^n x^(2 n)/((n + 1)! (2 n + 1))
            let (mut term, mut sum) = (1.0f64, 0.0);
            for n in 0..40 {
                sum += term / f64::from(2 * n + 1);
                term *= -x * x / f64::from(n + 2);
            }
            return 0.5 * l * sum;
        }
        let pi = std::f64::consts::PI.sqrt();
        pi * w / c * (erf(x) - (1.0 - (-x * x).exp()) / (x * pi))
    }

    /// The law over `dt` at a constant `b`.
    pub fn aged(t: f64, b: f64, dt: f64) -> f64 {
        let x = 2.0 * b * dt;
        let f = if x == 0.0 { 1.0 } else { -(-x).exp_m1() / x };
        (t * (-x).exp() + dt * f).min(1e12)
    }

    /// The root of the age a step conducts by, `dt/int dt/sqrt(tau)` over
    /// (20.17a) from `t` at a constant `b >= 0`, by Simpson's rule in
    /// `s = sqrt(t')`, where the integrand is smooth from an age of 0 too.
    pub fn mean_root(t: f64, b: f64, dt: f64) -> f64 {
        let n = 2000;
        let f = |s: f64| 2.0 * s / aged(t, b, s * s).sqrt().max(1e-300);
        let at = |i: usize| {
            let s = dt.sqrt() * i as f64 / f64::from(n);
            // At t = 0 and s = 0 the root of the age is s itself.
            if i == 0 { if t > 0.0 { 0.0 } else { 2.0 } } else { f(s) }
        };
        let inner: f64 = (1..n as usize).map(|i| if i % 2 == 1 { 4.0 } else { 2.0 } * at(i)).sum();
        dt / ((at(0) + inner + at(n as usize)) * dt.sqrt() / (3.0 * f64::from(n)))
    }

    /// (20.17k): of the sums over the cells, the liquid's volume, both fluids'
    /// kinetic energy and power at a step's start and end, the work, and the liquid's own kinetic
    /// energy at the end, the state `e` a step `dt` later.
    pub fn broken(e: &super::Energy, [v0, v1, k0, k1, p0, p1, w, own]: [f64; 8], dt: f64, nu: f64) -> super::Energy {
        let mut e = *e;
        let tau = 2.0 * std::f64::consts::PI;
        let part = 1.0 - (-dt * e.mode / tau).exp();
        let loss = w / v0 + 0.5 * dt * (p1 / v1 - p0 / v0) - (k1 / v1 - k0 / v0);
        e.time += dt;
        e.lost += loss;
        e.loss += (loss / dt - e.loss) * part;
        e.kinetic += (k1 / v1 - e.kinetic) * part;
        e.liquid += (own / v1 - e.liquid) * part;
        let known = e.time * e.mode > tau && 2.0 * e.liquid > e.unbroken;
        e.breaking = if known { (e.loss - 0.03 * e.mode * 2.0 * e.kinetic).max(0.0) } else { 0.0 };
        e.renewal = 0.08 * std::f64::consts::PI * (e.breaking / nu).sqrt();
        e.broke += if e.breaking > 0.0 { dt } else { 0.0 };
        e
    }

    /// (20.17l) of a surface of `area` on the cells.
    pub fn share(e: &super::Energy, area: f64) -> f64 {
        if e.breaking > 0.0 { 1.0 - e.breaking / e.loss * (1.0 - (e.level / area).min(1.0)) } else { 1.0 }
    }

    /// The way from a cell's centre to that of its liquid, `alpha` of a box
    /// `w`, `n` out of the liquid: `cuda/vof_interface_layer.cu`'s slab.
    pub fn offset(alpha: f64, n: DVec3, w: DVec3) -> DVec3 {
        let q = DVec3::new(n.x * w.x * w.x, n.y * w.y * w.y, n.z * w.z * w.z);
        let deep = q.dot(n).sqrt();
        if alpha <= 0.0 || alpha >= 1.0 || deep <= 0.0 { DVec3::ZERO } else { q * (-0.5 * (1.0 - alpha) / deep) }
    }

    /// The mean of `erf(z/l)` over the depths `z1` to `z2`.
    pub fn mean(z1: f64, z2: f64, l: f64) -> f64 {
        let (x1, x2) = (z1.max(0.0) / l, z2.max(0.0) / l);
        if x2 - x1 < 1e-6 {
            return erf(0.5 * (x1 + x2));
        }
        let f = |x: f64| x * erf(x) + (-x * x).exp() / std::f64::consts::PI.sqrt();
        (f(x2) - f(x1)) / (x2 - x1)
    }

    /// Per cell its faces: the area vector outwards, the neighbour if there is
    /// one, the line to it, the weight of the cell's own value, and the face
    /// (`(false, i)` a boundary one) with the sign of its flux out of the cell.
    pub struct Side {
        pub s: DVec3,
        pub to: Option<usize>,
        pub d: DVec3,
        pub w: f64,
        pub face: (bool, usize),
        pub sign: f64,
    }

    pub fn sides(hm: &HostMesh) -> Vec<Vec<Side>> {
        let x = hm.geom64();
        let mut out: Vec<Vec<Side>> = (0..hm.n_cells).map(|_| Vec::new()).collect();
        for f in 0..hm.n_internal_faces {
            let (p, n) = (hm.owner[f] as usize, hm.neighbour[f] as usize);
            let (d, w, face) = (x.c[n] - x.c[p], x.weights[f], (true, f));
            out[p].push(Side { s: x.sf[f], to: Some(n), d, w, face, sign: 1.0 });
            out[n].push(Side { s: -x.sf[f], to: Some(p), d: -d, w: 1.0 - w, face, sign: -1.0 });
        }
        for i in 0..hm.n_boundary_faces {
            let p = hm.b_face_cells[i] as usize;
            let mut side = Side { s: x.b_sf[i], to: None, d: DVec3::ZERO, w: 0.0, face: (false, i), sign: 1.0 };
            if let (Ok(n), Ok(j)) = (usize::try_from(hm.b_nbr_cell[i]), usize::try_from(hm.b_nbr_face[i])) {
                side.to = Some(n);
                side.d = x.b_cf[i] - x.c[p] + x.c[n] - x.b_cf[j];
                side.w = x.b_weights[i];
            }
            out[p].push(side);
        }
        out
    }

    /// The weighted mean of the known ages of `of`, by their roots; `None`
    /// without one.
    fn known(of: impl Iterator<Item = (Option<f64>, f64)>) -> Option<f64> {
        let (mut sum, mut weight) = (0.0, 0.0);
        for (t, w) in of {
            if let (Some(t), true) = (t, w > 0.0) {
                sum += w * t.sqrt();
                weight += w;
            }
        }
        (weight > 0.0).then(|| (sum / weight).powi(2))
    }

    /// (20.17c), one of `rounds` parts of a step: `flux` the liquid's out of
    /// each cell, m^3/s, in [`sides`]' order.
    pub fn carried(
        hm: &HostMesh,
        s: &[Vec<Side>],
        age: &[Option<f64>],
        alpha: [&[f64]; 2],
        flux: &[Vec<f64>],
        dt: f64,
        [round, rounds]: [i32; 2],
    ) -> Vec<Option<f64>> {
        let (v, part) = (hm.geom64().v, dt / f64::from(rounds));
        (0..hm.n_cells)
            .map(|c| {
                let a = alpha[0][c] + (alpha[1][c] - alpha[0][c]) * f64::from(round - 1) / f64::from(rounds);
                let out: f64 = flux[c].iter().map(|f| f.max(0.0)).sum();
                let own = std::iter::once((age[c], a * v[c] - out * part));
                let inward = s[c].iter().zip(&flux[c]).map(|(s, f)| (s.to.and_then(|n| age[n]), -f * part));
                known(own.chain(inward)).or(age[c])
            })
            .collect()
    }

    /// The surface's normal out of the liquid in a cell with a crossing face.
    fn out_of(s: &[Vec<Side>], alpha: &[f64], normal: &[DVec3], c: usize) -> Option<DVec3> {
        let liquid = alpha[c] >= 0.5;
        let crossing = || s[c].iter().filter(|s| s.to.is_some_and(|n| (alpha[n] >= 0.5) != liquid));
        crossing().next()?;
        let mut n = normal[c];
        if n.mag() == 0.0 {
            n = crossing().fold(DVec3::ZERO, |a, s| a + normal[s.to.expect("crossed")] * s.s.mag());
        }
        if n.mag() == 0.0 {
            n = crossing().fold(DVec3::ZERO, |a, s| if liquid { a + s.s } else { a - s.s });
        }
        Some(n / n.mag().max(1e-300))
    }

    /// (20.17i) of cell `c`: `th` the liquid's and the gas's `T - T_sat`,
    /// `root_a` the roots of their diffusivities.
    #[allow(clippy::too_many_arguments)]
    pub fn far(
        hm: &HostMesh,
        s: &[Vec<Side>],
        alpha: &[f64],
        normal: &[DVec3],
        age: &[Option<f64>],
        th: [&[f64]; 2],
        root_a: [f64; 2],
        c: usize,
    ) -> Option<f64> {
        let x = hm.geom64();
        let n = out_of(s, alpha, normal, c)?;
        let gas = usize::from(alpha[c] < 0.5);
        let inwards = if gas == 0 { -n } else { n };
        let ended = 8.0 * root_a[gas] * age[c]?.sqrt();
        let (mut a, mut deep, mut most) = (c, 0.0, th[gas][c]);
        for step in 1..=12 {
            let ways = s[a].iter().map(|side| {
                let d = if side.to.is_some() { side.d } else { x.b_cf[side.face.1] - x.c[a] };
                (inwards.dot(d) / d.mag(), inwards.dot(d), side.to)
            });
            let (_, by, to) = ways.fold((0.0, 0.0, None), |m, w| if w.0 > m.0 { w } else { m });
            a = to.filter(|&o| usize::from(alpha[o] < 0.5) == gas)?;
            deep += by;
            if th[gas][a].abs() > f64::abs(most) {
                most = th[gas][a];
            }
            if step >= 2 && deep >= ended {
                return Some(most);
            }
        }
        None
    }

    /// Of a cell of the surface: `b` and whether there was liquid to find it.
    pub fn strain(
        hm: &HostMesh,
        s: &[Vec<Side>],
        alpha: &[f64],
        normal: &[DVec3],
        u: &[DVec3],
        bu: &[DVec3],
        c: usize,
    ) -> Option<(f64, bool)> {
        if alpha[c] < 0.5 {
            return None;
        }
        let n = out_of(s, alpha, normal, c)?;
        let full = |c: usize| alpha[c] >= 0.999;
        let whole = |c: usize| full(c) && s[c].iter().all(|s| s.to.is_none_or(full));
        let mut a = c;
        for _ in 0..5 {
            if whole(a) {
                break;
            }
            let mut best = (0.0, None);
            for side in s[a].iter().filter(|s| s.to.is_some()) {
                let by = -n.dot(side.d) / side.d.mag();
                if by > best.0 {
                    best = (by, side.to);
                }
            }
            match best.1.filter(|&n| alpha[n] >= 0.5) {
                Some(next) => a = next,
                None => break,
            }
        }
        if !whole(a) {
            return Some((0.0, false));
        }
        let sum: f64 = s[a]
            .iter()
            .map(|side| {
                let by = match side.to {
                    Some(o) => (u[o] - u[a]) * (1.0 - side.w),
                    // Across a patch alone.
                    None => side.s * (side.s.dot(bu[side.face.1] - u[a]) / side.s.dot(side.s)),
                };
                n.dot(side.s) * n.dot(by)
            })
            .sum();
        Some((-sum / hm.geom64().v[a], true))
    }

    /// The surface's area in cell `c` of the liquid's: its crossing faces'
    /// through the planes of [`crossing`].
    pub fn area(s: &[Vec<Side>], alpha: &[f64], planes: &[Plane], c: usize) -> f64 {
        let of = |side: &Side| {
            let o = side.to?;
            let (_, n) = crossing(alpha[c], alpha[o], &planes[c], &planes[o], side.d)?;
            Some(n.dot(side.s).abs())
        };
        s[c].iter().filter_map(of).sum()
    }

    /// (20.17h): the budget after a step from the one before, `None` at a
    /// first, and the sums `[made, held, gain]`; and the part of the gain it
    /// has room for.
    pub fn granted(budget: Option<f64>, [made, held, gain]: [f64; 3]) -> (f64, f64) {
        let b = budget.map_or(held + gain, |b| b + made);
        (b, if b - held >= gain { 1.0 } else { ((b - held) / gain).max(0.0) })
    }

    /// One layer of cells more.
    pub fn spread(s: &[Vec<Side>], age: &[Option<f64>]) -> Vec<Option<f64>> {
        let of = |c: usize| known(s[c].iter().map(|s| (s.to.and_then(|n| age[n]), s.s.mag())));
        (0..age.len()).map(|c| age[c].or_else(|| of(c))).collect()
    }
}
