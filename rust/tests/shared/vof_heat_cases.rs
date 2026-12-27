// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The runs of SPEC-LIT 20.16's gates (`tests/vof_interface_heat.rs`) that
//! 20.17's (`tests/vof_interface_layer.rs`) take too: a box and its solver, the
//! two similarity solutions, and the tank and the column of nitrogen. The
//! root declares `mod tank_cases` beside this one.
//!
//! No GPL-licensed source was consulted.
#![allow(dead_code)]

use std::f64::consts::PI;

use ofgpu::blockgen::{self, BlockSpec, GradedAxis};
use ofgpu::field_setup::{setup_scalar_field_with, setup_vector_field_with, BcInputs};
use ofgpu::fv;
use ofgpu::io::case::{LinearSolverKind, Preconditioner, SolverControls};
use ofgpu::io::fields::{PatchFieldSpec, RawScalarField, RawVectorField};
use ofgpu::io::polymesh::PolyMeshRaw;
use ofgpu::vof::{PhaseChangeModel, Vof, VofControls, VofProperties, VofThermal};
use ofgpu::vof_interface_gravity::InterfaceGravity;
use ofgpu::vof_interface_heat::Kinetics;
use ofgpu::vof_interface_layer::SurfaceLayer;
use ofgpu::vof_thinc::{ThincControls, ThincGeometry, ThincSurface};
use ofgpu::{Gpu, GpuMesh, HostMesh, Result, Scalar, Vec3};

use super::tank_cases::{w64, G, SINGLE};

/// A box from the origin; a side is `wall`, `symmetry`, `open`, `empty`,
/// `cyclic` or `piston`, a wall whose velocity the test writes.
pub fn spec(n: [usize; 3], size: [f64; 3], types: [&str; 6]) -> BlockSpec {
    let axis = |i: usize| GradedAxis { lo: 0.0, hi: size[i] as Scalar, n: n[i], expansion: 1.0, two_sided: false };
    let mut b = BlockSpec {
        x: axis(0),
        y: axis(1),
        z: axis(2),
        windows: Vec::new(),
        patch_name: BlockSpec::default().patch_name,
        patch_type: types.map(|t| if matches!(t, "open" | "piston") { "patch" } else { t }.into()),
        cyclic: Vec::new(),
    };
    for a in (0..3).filter(|a| types[2 * a] == "cyclic") {
        b.set_cyclic_axis(a).expect("an axis made cyclic once");
    }
    b
}

/// A run: the mesh, what each side is, and the state it starts from.
/// Temperatures are from `T_sat`.
#[derive(Clone)]
pub struct Setup {
    pub size: [f64; 3],
    pub n: [usize; 3],
    /// [`spec`]'s words.
    pub sides: [&'static str; 6],
    /// The sides held at a temperature; every other one is adiabatic.
    pub held: [Option<f64>; 6],
    pub props: VofProperties,
    pub cp: [f64; 2],
    pub kappa: [f64; 2],
    pub t_sat: f64,
    pub latent: f64,
    pub kinetics: Kinetics,
    pub layer: SurfaceLayer,
    pub lee: Option<f64>,
    pub phase_change: bool,
    pub thinc: bool,
    /// Gas that comes back is at `T_sat`, and then conducts to it as well;
    /// otherwise the opening is adiabatic whichever way the gas goes.
    pub saturated_backflow: bool,
    pub gravity: InterfaceGravity,
    pub p_tolerance: f64,
    pub p_precon: Preconditioner,
    /// The momentum's convection.
    pub div_u: fv::DivScheme,
}

impl Setup {
    fn model(&self) -> PhaseChangeModel {
        let (t_sat, latent_heat) = (self.t_sat as Scalar, self.latent as Scalar);
        match self.lee {
            Some(r) => PhaseChangeModel::Lee { t_sat, latent_heat, r_evap: r as Scalar, r_cond: r as Scalar },
            None => PhaseChangeModel::InterfaceHeat { t_sat, latent_heat, kinetics: self.kinetics, layer: self.layer },
        }
    }

    pub fn mesh(&self) -> Result<(PolyMeshRaw, HostMesh)> {
        let s = spec(self.n, self.size, self.sides);
        Ok((blockgen::raw_mesh(&s)?, blockgen::build_mesh(&s)?))
    }

    fn solver(kind: LinearSolverKind, precon: Preconditioner, tolerance: f64) -> SolverControls {
        SolverControls {
            solver: kind,
            precon,
            tolerance: tolerance as Scalar,
            rel_tol: 0.0,
            max_iter: if SINGLE { 100 } else { 1000 },
            check_interval: 2,
            ..SolverControls::default()
        }
    }

    fn controls(&self) -> VofControls {
        let (kind, tight) = (LinearSolverKind::PBiCGStab, if SINGLE { 1e-6 } else { 1e-13 });
        VofControls {
            n_correctors: 2,
            max_sub_cycles: 200,
            u_solver: Self::solver(kind, Preconditioner::Diagonal, tight),
            // Not DIC: a line of cells is as many levels, one launch each.
            p_solver: SolverControls {
                check_interval: 1,
                ..Self::solver(LinearSolverKind::PCG, self.p_precon, self.p_tolerance)
            },
            sn_grad: fv::SnGradScheme::Uncorrected,
            interface_gravity: self.gravity,
            div_scheme: self.div_u,
            ..VofControls::default()
        }
    }

    /// The solver at the state given, ready to step.
    pub fn build<'m>(
        &self,
        gpu: &Gpu,
        (raw, hm): &(PolyMeshRaw, HostMesh),
        m: &'m GpuMesh,
        alpha: &[f64],
        th: &[f64],
    ) -> Result<Vof<'m>> {
        let mut vof = Vof::new(gpu, hm, m, self.props, self.controls())?;
        vof.enable_energy(
            gpu,
            VofThermal {
                cp1: self.cp[0] as Scalar,
                cp2: self.cp[1] as Scalar,
                kappa1: self.kappa[0] as Scalar,
                kappa2: self.kappa[1] as Scalar,
                prt: 0.85,
                div_scheme: fv::DivScheme::Upwind,
                grad_t: fv::GradScheme::GAUSS,
                sn_grad: fv::SnGradScheme::Uncorrected,
                t_solver: Self::solver(LinearSolverKind::PBiCGStab, Preconditioner::Diagonal, if SINGLE { 1e-6 } else { 1e-14 }),
                marangoni: None,
            },
        )?;
        if self.phase_change {
            vof.enable_phase_change(gpu, self.model())?;
        }
        if self.thinc {
            let t = ThincControls { beta: 2.0, surface: ThincSurface::Linear };
            vof.enable_thinc(gpu, &ThincGeometry::new(raw, hm)?, t)?;
        }
        let ps = |t: &str| PatchFieldSpec { type_name: t.into(), ..Default::default() };
        let value = |t: &str, v: f64| PatchFieldSpec { value: vec![v as Scalar], inlet_value: vec![v as Scalar], ..ps(t) };
        let names = BlockSpec::default().patch_name;
        let own = |i: usize| matches!(self.sides[i], "empty" | "cyclic");
        let side = |i: usize| PatchFieldSpec { neighbour_patch: Some(names[i ^ 1].clone()), ..ps(self.sides[i]) };
        let scalar = |name: &str, internal: Vec<f64>, f: &dyn Fn(usize) -> PatchFieldSpec| {
            let internal = internal.iter().map(|v| *v as Scalar).collect();
            let mut raw = RawScalarField { name: name.into(), internal, ..Default::default() };
            for (i, p) in names.iter().enumerate() {
                raw.boundary.insert(p.clone(), if own(i) { side(i) } else { f(i) });
            }
            raw
        };
        let open = |i: usize| self.sides[i] == "open";
        // What comes back through an opening is saturated vapour, except on
        // the liquid's side of the 1-D cases, where nothing does.
        let gas = |i: usize| open(i) && self.sides[i ^ 1] != "open" && self.gas_leaves();
        let a = scalar("alpha", alpha.to_vec(), &|i| match self.sides[i] {
            _ if gas(i) => value("inletOutlet", 0.0),
            "piston" => value("fixedValue", 1.0),
            _ => ps("zeroGradient"),
        });
        setup_scalar_field_with(gpu, vof.alpha_mut(), &a, hm, BcInputs::default())?;
        let p = scalar("p_rgh", vec![0.0; hm.n_cells], &|i| {
            if open(i) { value("fixedValue", 0.0) } else { ps("zeroGradient") }
        });
        setup_scalar_field_with(gpu, vof.p_rgh_mut(), &p, hm, BcInputs::default())?;
        let t = scalar("T", th.iter().map(|v| self.t_sat + v).collect(), &|i| match self.held[i] {
            Some(v) => value("fixedValue", self.t_sat + v),
            None if gas(i) && self.saturated_backflow => value("inletOutlet", self.t_sat),
            None => ps("zeroGradient"),
        });
        setup_scalar_field_with(gpu, vof.temperature_mut().expect("on"), &t, hm, BcInputs::default())?;
        let mut u = RawVectorField { name: "U".into(), internal: vec![Vec3::ZERO], ..Default::default() };
        for (i, p) in names.iter().enumerate() {
            let t = match self.sides[i] {
                "wall" => "noSlip",
                "piston" => "fixedValue",
                "open" if gas(i) => "pressureInletOutletVelocity",
                "open" => "zeroGradient",
                other => other,
            };
            let t = if own(i) { side(i) } else { PatchFieldSpec { value_v: vec![Vec3::ZERO], ..ps(t) } };
            u.boundary.insert(p.clone(), t);
        }
        setup_vector_field_with(gpu, vof.u_mut(), &u, hm, BcInputs::default())?;
        vof.initialise_flux_from_velocity(gpu)?;
        vof.initialise(gpu)?;
        Ok(vof)
    }

    /// Whether the opening is above the gas: `ymax`.
    fn gas_leaves(&self) -> bool {
        self.sides[3] == "open"
    }
}

pub fn wide(gpu: &Gpu, b: &ofgpu::DevBuf<Scalar>, n: usize) -> Result<Vec<f64>> {
    Ok(gpu.download(b)?.iter().take(n).map(|&v| w64(v)).collect())
}

/// `T - T_sat` of the liquid and of the gas.
pub fn phases(gpu: &Gpu, vof: &Vof<'_>, n: usize) -> Result<[Vec<f64>; 2]> {
    let [liquid, gas] = vof.superheat().expect("on");
    Ok([wide(gpu, liquid, n)?, wide(gpu, gas, n)?])
}

/// The fixture of SPEC-LIT 20.9's gate ST: liquid 10, vapour 1 kg/m^3, equal
/// `cp` and `kappa`, `St = 0.1`; no gravity, no surface tension.
pub fn stefan_setup(n: usize) -> Setup {
    Setup {
        size: [1e-3, 1e-5, 1e-5],
        n: [n, 1, 1],
        sides: ["wall", "open", "empty", "empty", "empty", "empty"],
        held: [Some(10.0), None, None, None, None, None],
        props: VofProperties { rho1: 10.0, rho2: 1.0, mu1: 1e-4, mu2: 1e-4, sigma: 0.0, g: Vec3::ZERO, c_alpha: 1.0 },
        cp: [1000.0; 2],
        kappa: [0.1; 2],
        t_sat: 373.15,
        latent: 1e5,
        kinetics: Kinetics::Equilibrium,
        layer: SurfaceLayer::Resolved,
        lee: None,
        phase_change: true,
        thinc: false,
        saturated_backflow: true,
        gravity: InterfaceGravity::Mixture,
        p_tolerance: if SINGLE { 1e-6 } else { 1e-13 },
        p_precon: Preconditioner::Gamg,
        div_u: fv::DivScheme::Upwind,
    }
}

/// A repeatable number in [0, 1).
pub fn scatter(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*seed >> 11) as f64 / (1u64 << 53) as f64
}

/// `erf` by its all-positive series, `2 x exp(-x^2)/sqrt(pi) sum (2 x^2)^n/(2n+1)!!`.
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
    2.0 / PI.sqrt() * x * (-x * x).exp() * sum
}

/// The root of a rising `f` between `lo` and `hi`.
pub fn root(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

/// A similarity solution of 1-D evaporation (SPEC-LIT 20.16): the interface
/// at `2 b sqrt(a t)`, `a` the diffusivity of the side that conducts.
#[derive(Clone, Copy)]
pub struct Similar {
    pub b: f64,
    pub a: f64,
    /// Half the interface's speed over the conducting side's, in `b`'s units.
    pub e: f64,
    pub hot: f64,
}

impl Similar {
    pub fn front(&self, t: f64) -> f64 {
        2.0 * self.b * (self.a * t).sqrt()
    }

    pub fn at_front(&self, x: f64) -> f64 {
        (x / (2.0 * self.b)).powi(2) / self.a
    }
}

/// Neumann's vapour layer on a hot wall, the vapour at rest.
pub fn stefan() -> Similar {
    let (a, hot) = (1e-4, 10.0);
    let b = root(|b| b * (b * b).exp() * erf(b) - 0.1 / PI.sqrt(), 1e-6, 2.0);
    Similar { b, a, e: 0.0, hot }
}

pub fn stefan_theta(s: &Similar, x: f64, t: f64) -> f64 {
    if x < s.front(t) { s.hot * (1.0 - erf(x / (2.0 * (s.a * t).sqrt())) / erf(s.b)) } else { 0.0 }
}

/// The sucking interface: superheated liquid that evaporates into vapour at
/// `T_sat` at rest, and is pushed away by it.
pub const SUCK: [f64; 6] = [100.0, 1.0, 2000.0, 0.1, 2e5, 5.0];

pub fn sucking() -> Similar {
    let [r1, r2, c, k, l, hot] = SUCK;
    let a = k / (r1 * c);
    let f = |b: f64| {
        let e = b * r2 / r1;
        r2 * l * b * a.sqrt() - k * hot * (-e * e).exp() / (PI.sqrt() * (1.0 - erf(e)) * a.sqrt())
    };
    let b = root(f, 1e-6, 200.0);
    Similar { b, a, e: b * r2 / r1, hot }
}

pub fn sucking_theta(s: &Similar, x: f64, t: f64) -> f64 {
    let v = (x - s.front(t)) / (2.0 * (s.a * t).sqrt());
    if v > 0.0 { s.hot * (erf(v + s.e) - erf(s.e)) / (1.0 - erf(s.e)) } else { 0.0 }
}

/// A tank of SLO-01's kind with an open top: slip walls, `n` cells a metre.
pub fn open_tank(nx: usize, gravity: InterfaceGravity) -> Setup {
    Setup {
        size: [1.0, 0.7, 1.0 / nx as f64],
        n: [nx, 7 * nx / 10, 1],
        sides: ["symmetry", "symmetry", "symmetry", "open", "empty", "empty"],
        held: [None; 6],
        props: VofProperties {
            rho1: 998.2,
            rho2: 1.2,
            mu1: 1.002e-3,
            mu2: 1.8e-5,
            sigma: 0.0,
            g: Vec3::new(0.0, -G as Scalar, 0.0),
            c_alpha: 1.0,
        },
        cp: [4182.0, 1005.0],
        kappa: [0.6, 0.026],
        latent: 2.26e6,
        gravity,
        p_tolerance: if SINGLE { 1e-6 } else { 1e-10 },
        div_u: fv::DivScheme::Upwind,
        ..stefan_setup(1)
    }
}

/// Nitrogen at 1 atm: the supervisor's textbook values, their source to be
/// checked in SLO-04. The tank is 0.2 m wide with 0.1 m of liquid.
pub fn nitrogen(n: [usize; 3], width: f64, gravity: InterfaceGravity) -> Setup {
    Setup {
        size: [width, 0.16, 0.01],
        n,
        sides: ["wall", "wall", "wall", "open", "empty", "empty"],
        props: VofProperties {
            rho1: 806.1,
            rho2: 4.612,
            mu1: 1.6e-4,
            mu2: 5.4e-6,
            sigma: 8.9e-3,
            g: Vec3::new(0.0, -G as Scalar, 0.0),
            c_alpha: 1.0,
        },
        cp: [2041.0, 1124.0],
        kappa: [0.146, 0.0075],
        t_sat: 77.355,
        latent: 1.992e5,
        p_tolerance: if SINGLE { 1e-6 } else { 1e-9 },
        div_u: fv::DivScheme::Upwind,
        ..open_tank(10, gravity)
    }
}

/// What a half space of nitrogen `hot` above `T_sat` evaporates in `time` by
/// conduction alone, kg/m^2.
pub fn half_space(hot: f64, time: f64) -> f64 {
    let s = nitrogen([1; 3], 0.2, InterfaceGravity::Mixture);
    let a = s.kappa[0] / (806.1 * s.cp[0]);
    2.0 * s.kappa[0] * hot * (time / (PI * a)).sqrt() / s.latent
}
