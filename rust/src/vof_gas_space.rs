// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The gas of a closed tank in `ofgpu-vof` (SLO-05, SPEC-LIT §20.21): its mass
//! and its energy, the pressure and the saturation they give, the volume the
//! vapour makes and the gas gives way by, a vent that holds a pressure, and the
//! gas's own age of its thermal layer. The state and its books are on the
//! device in f64 in both builds (`cuda/vof_gas_space.cu`); a step hands them on
//! with the numbers it brings to the host anyway.
//!
//! Written from:
//!   ofgpu SPEC-LIT.md §20.21 - the equations
//!   ultrafast-mode/src/solver.rs `start_gas` and src/case.rs `read_gas` - this
//!     repository's own; the start, the keys and the words are the same
//!
//! Provenance: ORIGINAL. No external source. No GPL-licensed source was
//! consulted.

use std::path::Path;

use cudarc::driver::{CudaFunction, PushKernelArg};

use crate::device::{cfg_for, DevBuf, Gpu, KernelSet};
use crate::error::{Error, Result};
use crate::field::{BcKind, GpuScalarField};
use crate::gas_law::{GasSpace, Law};
use crate::io::dict::{last_number, parse_switch};
use crate::ldu::GpuLduMatrix;
use crate::mesh::GpuMesh;
use crate::solver;
use crate::vof::{phase_names, PhaseChangeModel, VofProperties, VofThermal, BUOYANCY_NEEDS_HEAT};
use crate::vof_fluid::{read_properties, Named};
use crate::vof_interface_heat::Kinetics;
use crate::vof_interface_layer::{LayerStep, SurfaceLayer};
use crate::{Label, Scalar, Vec3};

fn refuse<T>(why: String) -> Result<T> {
    Err(Error::Config(format!("{why} (SPEC-LIT 20.21)")))
}

/// The state of the gas, SI, in the order of `cuda/vof_gas_space.cu`'s
/// `GasState`. `mean`, `off`, `surf` and `moved` count from the saturation the
/// run started at.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GasState {
    /// Pa, kg/m^3, kg, J, K.
    pub p: f64,
    pub rho: f64,
    pub mass: f64,
    pub energy: f64,
    pub t: f64,
    /// Of the saturated vapour, J/kg.
    pub enthalpy: f64,
    pub latent: f64,
    pub mean: f64,
    pub off: f64,
    pub surf: [f64; 2],
    pub moved: [f64; 2],
    pub held: f64,
    pub sink: f64,
    pub sink0: f64,
    /// kg, since the start and in the last step.
    pub vented: f64,
    pub vent: f64,
    /// 0; 1: no pressure; 2 and 3: below and above the tables.
    pub diverged: f64,
}

impl GasState {
    pub const LEN: usize = 19;

    pub fn numbers(&self) -> [f64; Self::LEN] {
        let s = self;
        [
            s.p, s.rho, s.mass, s.energy, s.t, s.enthalpy, s.latent, s.mean, s.off, s.surf[0], s.surf[1], s.moved[0],
            s.moved[1], s.held, s.sink, s.sink0, s.vented, s.vent, s.diverged,
        ]
    }

    pub fn of(v: &[f64; Self::LEN]) -> Self {
        let [p, rho, mass, energy, t, enthalpy, latent, mean, off, s0, s1, m0, m1, held, sink, sink0, vented, vent, diverged] = *v;
        let (surf, moved) = ([s0, s1], [m0, m1]);
        Self { p, rho, mass, energy, t, enthalpy, latent, mean, off, surf, moved, held, sink, sink0, vented, vent, diverged }
    }
}

/// What the history and the last lines of a run say of the gas (SPEC-LIT
/// 20.21).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GasMeasure {
    /// Pa, K, kg, K.
    pub p: f64,
    pub t_sat: f64,
    pub mass: f64,
    pub t: f64,
    /// J: with [`Self::p`] times the gas's room, what the balances are held to.
    pub energy: f64,
    /// kg since the start, and in the last step.
    pub vented: f64,
    pub vent: f64,
    /// The surface's temperature as the last solve of the heat had it, K.
    pub t_surface: f64,
}

// ==========================================================================
//  The case (SPEC-LIT 20.12, 20.21)
// ==========================================================================

/// `gasSpace` as a case states it, on either route.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct StatedGas {
    pub pressure: Option<f64>,
    /// `vent`, with its `setPressure` and its `mode`.
    pub vent: Option<(Option<f64>, Option<String>)>,
}

/// The gas space of a case whose fluid is `named` or whose vapour is stated:
/// `rho`, `t_sat`, `latent` and `cp` are then the vapour's. `at` is the block's
/// name in the case.
pub fn settle(at: &str, s: &StatedGas, named: Option<&Named>, [rho, t_sat, latent, cp]: [f64; 4]) -> Result<GasSpace> {
    let (pressure, law) = match named {
        Some(f) => {
            if s.pressure.is_some() {
                let by = at.replace("gasSpace", "pressure");
                return refuse(format!("{at}.pressure: {by} states it, for the fluid named beside it"));
            }
            // Of `values` the vapour's density is the second of its key.
            let word = |k: &str| k.rsplit(['.', '/']).next().unwrap_or(k).to_string();
            let vapour = f.values.iter().filter(|v| word(&v.key) == "rho").nth(1);
            let taken = f.values.iter().filter(|v| ["TSat", "latentHeat"].contains(&word(&v.key).as_str()));
            if let Some(v) = vapour.into_iter().chain(taken).find(|v| v.own) {
                return refuse(format!("{}: {at} takes it from the table of {}, at every pressure; leave it out", v.key, f.fluid.name()));
            }
            (f.pressure, Law::of(f.fluid, f.pressure)?)
        }
        None => {
            let p = above_zero(&format!("{at}.pressure"), s.pressure)?;
            (p, Law::stated(p, rho, t_sat, latent, cp)?)
        }
    };
    let vent = match &s.vent {
        None => None,
        Some((set, mode)) => {
            if let Some(m) = mode.as_ref().filter(|m| *m != "hold") {
                return refuse(format!("{at}.vent.mode: \"{m}\"; ofgpu-vof knows \"hold\" alone"));
            }
            let key = format!("{at}.vent.setPressure");
            let set = above_zero(&key, *set)?;
            if set < pressure {
                return refuse(format!("{key}: {set} Pa; the tank starts above it, at {pressure} Pa"));
            }
            if set > law.range.1 {
                return refuse(format!("{key}: {set} Pa; the tables of the gas end at {:.0} Pa, {}", law.range.1, law.bounds[1]));
            }
            Some(set)
        }
    };
    Ok(GasSpace { vent, pressure, law })
}

/// [`settle`] for a case whose phase change is `change`, which then starts at
/// the saturation of the tables. `at` and `model` are the blocks' names; `cp`
/// the vapour's.
pub fn close(
    at: &str,
    model: &str,
    s: &StatedGas,
    named: Option<&Named>,
    props: &VofProperties,
    cp: f64,
    change: &mut Option<PhaseChangeModel>,
) -> Result<GasSpace> {
    let Some(PhaseChangeModel::InterfaceHeat { t_sat, latent_heat, kinetics, layer }) = change else {
        return refuse(format!("{at}: the pressure of a closed tank follows from its heat; it needs {model}, model InterfaceHeat"));
    };
    if *layer == SurfaceLayer::Resolved {
        return refuse(format!("{model}.layer: \"none\" beside {at}, whose surface needs \"age\""));
    }
    if *kinetics != Kinetics::Equilibrium {
        return refuse(format!(
            "{model}.kinetics: \"{}\" beside {at}, which holds the surface at the saturation of its pressure (\"none\")",
            kinetics.name()
        ));
    }
    let space = settle(at, s, named, [f64::from(props.rho2), f64::from(*t_sat), f64::from(*latent_heat), cp])?;
    let (p, l) = (space.pressure, &space.law);
    (*t_sat, *latent_heat) = (l.t_sat(p) as Scalar, l.latent(p) as Scalar);
    Ok(space)
}

/// The liquid's thermal expansion of a case with buoyancy.
pub fn expansion(key: &str, beta: Option<f64>, change: Option<&PhaseChangeModel>) -> Result<f64> {
    if !matches!(change, Some(PhaseChangeModel::InterfaceHeat { .. })) {
        return Err(Error::Config(BUOYANCY_NEEDS_HEAT.into()));
    }
    match beta {
        None => refuse(format!("{key}: missing")),
        Some(b) if b.is_finite() && b >= 0.0 => Ok(b),
        Some(b) => refuse(format!("{key}: {b}; a thermal expansion, 1/K, not below 0")),
    }
}

/// `gasSpace`, `buoyancy` and the liquid's `beta` of a case directory, in
/// `constant/transportProperties` or `physicalProperties`.
pub fn of_directory(
    case: &Path,
    props: &VofProperties,
    thermal: Option<&VofThermal>,
    change: &mut Option<PhaseChangeModel>,
) -> Result<(Option<GasSpace>, Option<f64>)> {
    let paths = ["transportProperties", "physicalProperties"].map(|n| case.join("constant").join(n));
    let Some(path) = paths.iter().find(|p| p.exists()) else { return Ok((None, None)) };
    let (d, named) = read_properties(path, thermal.is_some())?;
    let number = |key: &str| d.get(key).map(|v| last_number(v).unwrap_or(f64::NAN));
    let space = if d.dict_exists("gasSpace") || d.has("gasSpace") {
        let read = ["", "pressure", "vent/", "vent/setPressure", "vent/mode"];
        let mut keys = d.entries.keys().filter_map(|k| k.strip_prefix("gasSpace/"));
        if let Some(k) = keys.find(|k| !read.contains(k)) {
            return refuse(format!("gasSpace/{k}: ofgpu-vof does not know this entry; gasSpace has pressure and vent"));
        }
        let vent = d.dict_exists("gasSpace/vent").then(|| {
            let mode = d.get("gasSpace/vent/mode").map(|m| m.trim().trim_matches('"').to_string());
            (number("gasSpace/vent/setPressure"), mode)
        });
        let stated = StatedGas { pressure: number("gasSpace/pressure"), vent };
        let cp = thermal.map_or(0.0, |t| f64::from(t.cp2));
        Some(close("gasSpace", "phaseChangeModel", &stated, named.as_ref(), props, cp, change)?)
    } else {
        None
    };
    let on = match d.get("buoyancy") {
        None => false,
        Some(w) => match parse_switch(w.trim()) {
            Some(b) => b,
            None => return refuse(format!("buoyancy: \"{}\"; it is yes or no", w.trim())),
        },
    };
    let names = phase_names(case)?;
    for (i, name) in names.iter().enumerate() {
        let key = format!("{name}/beta");
        if d.has(&key) && !(on && i == 0) {
            return refuse(format!("{key}: {}", if i == 0 { "read with buoyancy yes alone" } else { "the gas expands by 1/T; leave it out" }));
        }
    }
    let key = format!("{}/beta", names[0]);
    let beta = on.then(|| expansion(&key, number(&key), change.as_ref())).transpose()?;
    Ok((space, beta))
}

fn above_zero(key: &str, v: Option<f64>) -> Result<f64> {
    match v {
        None => refuse(format!("{key}: missing")),
        Some(v) if v.is_finite() && v > 0.0 => Ok(v),
        Some(v) => refuse(format!("{key}: {v}; it is above zero")),
    }
}

/// What the start of a run says of a closed tank.
pub fn describe(space: &GasSpace, named: bool) -> String {
    let mut s = format!("gas space: closed, {} Pa at the start", space.pressure);
    if let Some(set) = space.vent {
        s += &format!(", a vent that holds {set} Pa");
    }
    s += " (SPEC-LIT 20.21)";
    if !named {
        s += "\n  vof.gasSpace without vof.fluid: the gas keeps the p/(rho T) of the vapour the case states, taken as saturated at the \
              pressure it starts at, and saturation follows Clausius and Clapeyron with one latent heat";
    }
    s + "\n  vof.gasSpace: the density of the vapour above is that of saturation; the gas starts with the density of its pressure and mean \
         temperature. The flow keeps that density for the gas's inertia; its mass, its heat and the volume the vapour makes go by the \
         density of the time"
}

// ==========================================================================
//  The device
// ==========================================================================

/// Sums of a step: `cuda/vof_gas_space.cu`'s `GAS_SUMS`.
const SUMS: usize = 8;

/// §20.21's state. Made by [`crate::vof::Vof::enable_gas_space`] alone.
pub(crate) struct GasTank {
    pub space: GasSpace,
    /// Of the start, as the kernels have it: T_sat, K, and `rho2 cp2`.
    t_start: f64,
    rc2: f64,
    /// The tank's volume, m^3.
    volume: f64,
    /// `GasLaw` and [`GasState`].
    law: DevBuf<f64>,
    pub state: DevBuf<f64>,
    table: DevBuf<f64>,
    parts: DevBuf<f64>,
    /// (20.21h): the volume of gas each cell was given in the step, m^3/s.
    pub fresh: DevBuf<Scalar>,
    put_k: CudaFunction,
    look_k: CudaFunction,
    dilate_k: CudaFunction,
    fresh_k: CudaFunction,
    rows_k: CudaFunction,
    still_k: CudaFunction,
    continuity_k: CudaFunction,
    sums_k: CudaFunction,
    step_k: CudaFunction,
    wall_flux_k: CudaFunction,
    /// Does `T` have a wall with a heat flux? Of the first solve, on the host.
    flux_walls: Option<bool>,
}

impl GasTank {
    pub(crate) fn new(
        gpu: &Gpu,
        m: &GpuMesh,
        k: &KernelSet,
        space: &GasSpace,
        props: &VofProperties,
        th: &VofThermal,
        [t_sat, latent]: [Scalar; 2],
    ) -> Result<Self> {
        let n = m.n_cells;
        let volume: f64 = gpu.download(&m.v)?.iter().take(n).map(|v| f64::from(*v)).sum();
        let [rho1, rho2, cp, t_start] = [props.rho1, props.rho2, th.cp2, t_sat].map(f64::from);
        let l = &space.law;
        let law = [
            l.p0, l.dp, l.drho, l.range.0, l.range.1, space.vent.unwrap_or(0.0), t_start, f64::from(latent), volume, rho1, rho2,
            cp, l.cv,
        ];
        // Until the start is known the gas is the flow's own.
        let still = GasState { p: space.pressure, rho: rho2, mass: 1.0, latent: f64::from(latent), t: t_start, ..GasState::default() };
        let s = Self {
            space: space.clone(),
            t_start,
            rc2: f64::from(props.rho2 * th.cp2),
            volume,
            law: gpu.upload(&law)?,
            state: gpu.upload(&still.numbers())?,
            table: gpu.upload(&l.nodes())?,
            parts: gpu.zeros(SUMS * solver::reduce_partitions(n))?,
            fresh: gpu.zeros(m.n_local().max(1))?,
            put_k: k.func("vofGasPut")?,
            look_k: k.func("vofGasLook")?,
            dilate_k: k.func("vofGasDilate")?,
            fresh_k: k.func("vofGasFresh")?,
            rows_k: k.func("vofGasRows")?,
            still_k: k.func("vofGasStill")?,
            continuity_k: k.func("vofGasContinuity")?,
            sums_k: k.func("vofGasSums")?,
            step_k: k.func("vofGasStep")?,
            wall_flux_k: k.func("vofGasWallFlux")?,
            flux_walls: None,
        };
        s.put(gpu)?;
        Ok(s)
    }

    /// The module's own copy of [`Self::state`].
    fn put(&self, gpu: &Gpu) -> Result<()> {
        unsafe {
            gpu.stream().launch_builder(&self.put_k).arg(&self.law).arg(&self.state).launch(cfg_for(1))?;
        }
        Ok(())
    }

    pub(crate) fn set_state(&mut self, gpu: &Gpu, s: &GasState) -> Result<()> {
        gpu.write(&mut self.state, &s.numbers())?;
        self.put(gpu)
    }

    /// The start: the density of the case's pressure and of the mean
    /// temperature the gas's cells have, on the host, once.
    pub(crate) fn start(&mut self, gpu: &Gpu, m: &GpuMesh, alpha: &DevBuf<Scalar>, th: &DevBuf<Scalar>) -> Result<()> {
        let (a, th, v) = (gpu.download(alpha)?, gpu.download(th)?, gpu.download(&m.v)?);
        let (mut liquid, mut room, mut content, mut held) = (0.0, 0.0, 0.0, 0.0);
        for c in 0..m.n_cells {
            let [a, th, v] = [a[c], th[c], v[c]].map(f64::from);
            let gas = (1.0 - a).max(0.0) * v;
            liquid += a * v;
            room += gas;
            content += gas * th;
            held += (1.0 - a) * v * th;
        }
        let space = self.volume - liquid;
        if space * (m.n_cells as f64) < self.volume {
            return refuse("vof.gasSpace: the tank is full; there is no gas to hold the pressure".into());
        }
        let (p, l) = (self.space.pressure, &self.space.law);
        let mean = content / room;
        let t = self.t_start + mean;
        let rho = l.density(p, t)?;
        let sat = l.t_sat(p) - self.t_start;
        let s = GasState {
            p,
            rho,
            mass: rho * space,
            energy: rho * space * l.energy(rho, t),
            t,
            enthalpy: l.enthalpy(p),
            latent: l.latent(p),
            mean,
            surf: [sat; 2],
            held,
            ..GasState::default()
        };
        self.set_state(gpu, &s)
    }

    /// What the last step left ([`Self::state`] in the step's block), or why
    /// the run cannot go on.
    pub(crate) fn measure(&self, s: &GasState) -> GasMeasure {
        GasMeasure {
            p: s.p,
            t_sat: self.t_start + s.surf[0],
            mass: s.mass,
            t: s.t,
            energy: s.energy,
            vented: s.vented,
            vent: s.vent,
            t_surface: self.t_start + s.surf[0] - s.moved[0],
        }
    }

    pub(crate) fn check(&self, s: &GasState) -> Result<()> {
        let l = &self.space.law;
        if s.diverged == 0.0 {
            return Ok(());
        }
        if s.diverged == 1.0 {
            return refuse(format!("the gas of the closed tank has no pressure any more: {} kg of it hold {} J", s.mass, s.energy));
        }
        let low = s.diverged == 2.0;
        refuse(format!(
            "the pressure of the gas space passed {}: {:.1} Pa, and the tables end at {:.1} Pa, {}",
            if low { "below what there are properties for" } else { "above what there are properties for" },
            s.p,
            if low { l.range.0 } else { l.range.1 },
            l.bounds[usize::from(!low)]
        ))
    }

    /// Measured numbers are of the last solve between two calls.
    pub(crate) fn look(&self, gpu: &Gpu) -> Result<()> {
        unsafe {
            gpu.stream().launch_builder(&self.look_k).launch(cfg_for(1))?;
        }
        Ok(())
    }

    /// `x += V div u`'s two parts, with `k` one of the kernels that do so.
    fn volumes(gpu: &Gpu, m: &GpuMesh, k: &CudaFunction, x: &mut DevBuf<Scalar>, alpha: &DevBuf<Scalar>, mdot: &DevBuf<Scalar>) -> Result<()> {
        let nl = m.n_cells as Label;
        unsafe {
            gpu.stream().launch_builder(k).arg(x).arg(alpha).arg(mdot).arg(&m.v).arg(&nl).launch(cfg_for(m.n_cells))?;
        }
        Ok(())
    }

    /// (20.21g) in the pressure equation's source.
    pub(crate) fn dilate(&self, gpu: &Gpu, m: &GpuMesh, source: &mut DevBuf<Scalar>, alpha: &DevBuf<Scalar>, mdot: &DevBuf<Scalar>) -> Result<()> {
        Self::volumes(gpu, m, &self.dilate_k, source, alpha, mdot)
    }

    /// The same taken out of what the fluxes of the cells add up to.
    pub(crate) fn continuity(&self, gpu: &Gpu, m: &GpuMesh, div: &mut DevBuf<Scalar>, alpha: &DevBuf<Scalar>, mdot: &DevBuf<Scalar>) -> Result<()> {
        Self::volumes(gpu, m, &self.continuity_k, div, alpha, mdot)
    }

    /// [`Self::fresh`] from the cells' sums of `phi`, which it holds.
    pub(crate) fn find_fresh(&mut self, gpu: &Gpu, m: &GpuMesh, alpha0: &DevBuf<Scalar>, mdot: &DevBuf<Scalar>) -> Result<()> {
        Self::volumes(gpu, m, &self.fresh_k, &mut self.fresh, alpha0, mdot)
    }

    /// (20.21h) in a phase's rows; `rc` of a full cell.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rows(
        &self,
        gpu: &Gpu,
        m: &GpuMesh,
        a: &mut GpuLduMatrix,
        alpha0: &DevBuf<Scalar>,
        mdot: &DevBuf<Scalar>,
        rc: Scalar,
        phase: usize,
    ) -> Result<()> {
        let (nl, gas) = (m.n_cells as Label, phase as Label);
        unsafe {
            gpu.stream()
                .launch_builder(&self.rows_k)
                .arg(&mut a.diag)
                .arg(&mut a.source)
                .arg(&self.fresh)
                .arg(alpha0)
                .arg(mdot)
                .arg(&m.v)
                .arg(&rc)
                .arg(&gas)
                .arg(&nl)
                .launch(cfg_for(m.n_cells))?;
        }
        Ok(())
    }

    /// `fixedFluxTemperature` of a phase whose conductances are `k_mag_sf`;
    /// `q` is what `t` was read with.
    pub(crate) fn wall_flux(&mut self, gpu: &Gpu, m: &GpuMesh, t: &mut GpuScalarField, q: &DevBuf<Scalar>, k_mag_sf: &DevBuf<Scalar>, phase: usize) -> Result<()> {
        let any = match self.flux_walls {
            Some(any) => any,
            None => gpu.download(&t.bc_kind)?.contains(&(BcKind::FixedFluxTemperature as Label)),
        };
        self.flux_walls = Some(any);
        if any {
            let nbf = m.n_boundary_faces;
            let (gas, nl) = (phase as Label, nbf as Label);
            unsafe {
                gpu.stream()
                    .launch_builder(&self.wall_flux_k)
                    .arg(&mut t.ref_grad)
                    .arg(q)
                    .arg(&t.bc_kind)
                    .arg(k_mag_sf)
                    .arg(&m.b_mag_sf)
                    .arg(&gas)
                    .arg(&nl)
                    .launch(cfg_for(nbf))?;
            }
        }
        Ok(())
    }

    /// The momentum's rows of what gives way (20.21g).
    pub(crate) fn still(&self, gpu: &Gpu, m: &GpuMesh, diag: &mut DevBuf<Scalar>, alpha0: &DevBuf<Scalar>) -> Result<()> {
        let nl = m.n_cells as Label;
        unsafe {
            gpu.stream().launch_builder(&self.still_k).arg(diag).arg(alpha0).arg(&m.v).arg(&nl).launch(cfg_for(m.n_cells))?;
        }
        Ok(())
    }

    /// (20.21i) to (20.21k), after the solve of the heat: `th` and `rc` the
    /// gas's of now.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step(
        &mut self,
        gpu: &Gpu,
        m: &GpuMesh,
        alpha: &GpuScalarField,
        mdot: &DevBuf<Scalar>,
        th: &DevBuf<Scalar>,
        rc: &DevBuf<Scalar>,
        dt: Scalar,
    ) -> Result<()> {
        let nl = m.n_cells as Label;
        let (cfg, parts) = solver::reduce_geometry(m.n_cells);
        let (np, dt) = (parts as Label, f64::from(dt));
        unsafe {
            gpu.stream()
                .launch_builder(&self.sums_k)
                .arg(&mut self.parts)
                .arg(&alpha.f0)
                .arg(&alpha.f)
                .arg(mdot)
                .arg(th)
                .arg(rc)
                .arg(&self.fresh)
                .arg(&m.v)
                .arg(&self.rc2)
                .arg(&nl)
                .launch(cfg)?;
            gpu.stream()
                .launch_builder(&self.step_k)
                .arg(&self.parts)
                .arg(&self.table)
                .arg(&mut self.state)
                .arg(&np)
                .arg(&dt)
                .launch(solver::one_block())?;
        }
        Ok(())
    }
}

/// The gas's own age (20.21j), where the liquid's is `Layer`'s: a change of the
/// pressure renews them by different shares.
pub(crate) struct GasAge {
    pub age: DevBuf<Scalar>,
    age0: DevBuf<Scalar>,
    tmp: DevBuf<Scalar>,
    pub root: DevBuf<Scalar>,
    pub start: DevBuf<Scalar>,
    moved_k: CudaFunction,
    age_k: CudaFunction,
}

impl GasAge {
    pub(crate) fn new(gpu: &Gpu, k: &KernelSet, n: usize, initial: Scalar) -> Result<Self> {
        Ok(Self {
            age: gpu.upload(&vec![initial; n])?,
            age0: gpu.upload(&vec![initial; n])?,
            tmp: gpu.zeros(n)?,
            root: gpu.zeros(n)?,
            start: gpu.zeros(n)?,
            moved_k: k.func("vofGasMoved")?,
            age_k: k.func("vofGasAge")?,
        })
    }

    /// A step begins: what is now is its start.
    pub(crate) fn begin(&mut self) {
        std::mem::swap(&mut self.age, &mut self.age0);
    }

    /// (20.21j) on both ages at the step's start; `shift` gets what it did to
    /// the root of the liquid's.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moved(
        &mut self,
        gpu: &Gpu,
        m: &GpuMesh,
        [age, shift]: [&mut DevBuf<Scalar>; 2],
        alpha: &DevBuf<Scalar>,
        normal: &DevBuf<Vec3>,
        th: &[DevBuf<Scalar>; 2],
        [a1, a2]: [Scalar; 2],
    ) -> Result<()> {
        let nl = m.n_cells as Label;
        unsafe {
            gpu.stream()
                .launch_builder(&self.moved_k)
                .arg(age)
                .arg(&mut self.age0)
                .arg(shift)
                .arg(&th[0])
                .arg(&th[1])
                .arg(alpha)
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
                .arg(&a1)
                .arg(&a2)
                .arg(&nl)
                .launch(cfg_for(m.n_cells))?;
        }
        Ok(())
    }

    /// The gas's age carried as the liquid's is, by the same kernel.
    pub(crate) fn carry(
        &mut self,
        gpu: &Gpu,
        m: &GpuMesh,
        k: &CudaFunction,
        alpha: &GpuScalarField,
        s: &LayerStep<'_>,
        rounds: Label,
    ) -> Result<()> {
        let nl = m.n_cells as Label;
        for round in 1..=rounds {
            std::mem::swap(&mut self.tmp, &mut self.age);
            let from = if round == 1 { &self.age0 } else { &self.tmp };
            unsafe {
                gpu.stream()
                    .launch_builder(k)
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
                    .arg(&s.dt)
                    .arg(&round)
                    .arg(&rounds)
                    .arg(&nl)
                    .launch(cfg_for(m.n_cells))?;
            }
        }
        Ok(())
    }

    /// Over the step by the liquid's `[age, b, part granted]`, then two layers
    /// of cells more with the kernel `spread`.
    pub(crate) fn advance(
        &mut self,
        gpu: &Gpu,
        m: &GpuMesh,
        spread: &CudaFunction,
        [age, strain, part]: [&DevBuf<Scalar>; 3],
        dt: Scalar,
        resolved: Label,
    ) -> Result<()> {
        let nl = m.n_cells as Label;
        unsafe {
            gpu.stream()
                .launch_builder(&self.age_k)
                .arg(&mut self.tmp)
                .arg(&mut self.root)
                .arg(&mut self.start)
                .arg(&self.age)
                .arg(age)
                .arg(strain)
                .arg(part)
                .arg(&dt)
                .arg(&resolved)
                .arg(&nl)
                .launch(cfg_for(m.n_cells))?;
        }
        for _ in 0..2 {
            unsafe {
                gpu.stream()
                    .launch_builder(spread)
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
                    .launch(cfg_for(m.n_cells))?;
            }
            std::mem::swap(&mut self.age, &mut self.tmp);
        }
        std::mem::swap(&mut self.age, &mut self.tmp);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(name: &str, dict: &str, edit: &[(&str, &str)]) -> Result<(Option<GasSpace>, Option<f64>, Option<PhaseChangeModel>)> {
        let dir = std::env::temp_dir().join(format!("ofgpu_gas_dir_{}_{name}", std::process::id()));
        for d in ["constant", "0"] {
            std::fs::create_dir_all(dir.join(d)).unwrap();
        }
        let mut dict = dict.to_string();
        for (from, to) in edit {
            assert!(dict.contains(from), "{from}");
            dict = dict.replace(from, to);
        }
        std::fs::write(dir.join("constant/transportProperties"), dict).unwrap();
        std::fs::write(dir.join("0/T"), "").unwrap();
        let props = VofProperties { rho1: 806.0, rho2: 4.6, mu1: 1.6e-4, mu2: 5.4e-6, ..Default::default() };
        let th = VofThermal { cp2: 1123.0, ..Default::default() };
        let read = || {
            let mut change = PhaseChangeModel::from_case(&dir, &props)?;
            let (space, beta) = of_directory(&dir, &props, Some(&th), &mut change)?;
            Ok((space, beta, change))
        };
        let r = read();
        std::fs::remove_dir_all(&dir).ok();
        r
    }

    /// The words of a case directory give what JSONC's give, and are refused as
    /// they are.
    #[test]
    fn a_directory_has_the_same_words() {
        let dict = "FoamFile { version 2.0; format ascii; class dictionary; object transportProperties; }\nphases (a b);\n\
            a { }\nb { }\nfluid nitrogen; pressure 101325;\nphaseChangeModel InterfaceHeat;\n\
            gasSpace { vent { setPressure 105000; mode hold; } }\nbuoyancy yes;\n";
        let (space, beta, change) = read("a", dict, &[]).unwrap();
        let space = space.unwrap();
        assert_eq!((space.pressure, space.vent), (101325.0, Some(105000.0)));
        assert!(beta.is_some_and(|b| (0.005..0.006).contains(&b)), "{beta:?}");
        let Some(PhaseChangeModel::InterfaceHeat { t_sat, latent_heat, layer, .. }) = change else { panic!("{change:?}") };
        assert!(layer != SurfaceLayer::Resolved);
        assert_eq!((t_sat, latent_heat), (space.law.t_sat(101325.0) as Scalar, space.law.latent(101325.0) as Scalar));
        assert_eq!(read("b", dict, &[("a { }", "a { beta 0.004; }")]).unwrap().1, Some(0.004));
        for (from, to, word) in [
            ("setPressure 105000;", "", "gasSpace.vent.setPressure: missing"),
            ("mode hold;", "mode cycle;", "hold"),
            ("setPressure 105000;", "setPressure 1e5;", "starts above it"),
            ("gasSpace { ", "gasSpace { pressure 1e5; ", "states it"),
            ("gasSpace { ", "gasSpace { gamma 1.4; ", "gasSpace/gamma"),
            ("buoyancy yes;", "buoyancy maybe;", "yes or no"),
            ("b { }", "b { beta 0.01; }", "1/T"),
            ("phaseChangeModel InterfaceHeat;", "", "model InterfaceHeat"),
            ("phaseChangeModel InterfaceHeat;", "phaseChangeModel InterfaceHeat; InterfaceHeatCoeffs { layer none; }", "layer"),
        ] {
            let e = read("c", dict, &[(from, to)]).map(|_| ()).expect_err(to).to_string();
            assert!(e.contains(word), "{to}: {e}");
        }
        let e = read("d", dict, &[("buoyancy yes;", ""), ("a { }", "a { beta 0.004; }")]).map(|_| ()).expect_err("beta alone").to_string();
        assert!(e.contains("read with buoyancy yes alone"), "{e}");
        let (space, beta, _) = read("e", dict, &[("buoyancy yes;", ""), ("gasSpace { vent { setPressure 105000; mode hold; } }", "")]).unwrap();
        assert!(space.is_none() && beta.is_none());
    }

    /// The two crates share the tables' file and no dependency. A change is made
    /// in `ultrafast-mode/`, whose tests hold the tables, and copied here.
    #[test]
    fn the_law_is_the_fast_solver_s_byte_for_byte() {
        let here = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let read = |p: &str| {
            let text = std::fs::read_to_string(here.join(p)).unwrap_or_else(|e| panic!("{p}: {e}"));
            let at = text.find("/// Nodes of a table over ln p").unwrap_or_else(|| panic!("{p}: no tables in it"));
            text[at..].to_string()
        };
        assert!(
            read("src/gas_law.rs") == read("../ultrafast-mode/src/gas.rs"),
            "rust/src/gas_law.rs is not ultrafast-mode/src/gas.rs from `NODES` on; copy that part over this one"
        );
    }
}
