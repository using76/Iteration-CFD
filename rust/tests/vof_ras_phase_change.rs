// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT 20.6 (T20-SLO-03) - the RAS closures beside phase change and
//! under a step that changes, through the public API:
//!
//! * R1 - `k` and the dissipation field of an evaporating column stay uniform
//!   across the surface, where the flux diverges, and decay by the closure's
//!   own discrete Euler law, with `bounded` entries and no dilatation in the
//!   sources; printed beside it, the same run without either;
//! * R2 - a uniform `nu_t` gives the temperature, the phase fraction and the
//!   evaporated mass of a laminar run whose conductivities are raised by
//!   `rho cp nu_t/Prt`;
//! * R3 - `set_delta_t`: steps that change follow the law, steps that do not
//!   give the bits of the constructed step.
//!
//! A row that misses prints `[20.6] MISSED` and, in f64, fails the test after
//! its last row. A machine without a card passes vacuously.
//!
//! No GPL-licensed source was consulted.

use ofgpu::blockgen::{self, BlockSpec, GradedAxis};
use ofgpu::field_setup::{
    setup_scalar_field, setup_scalar_field_with, setup_vector_field_with, BcInputs, NutRoughness, WallFaces,
};
use ofgpu::io::case::{CaseControls, LinearSolverKind, Preconditioner, SolverControls};
use ofgpu::io::dict::FoamDict;
use ofgpu::io::fields::{PatchFieldSpec, RawScalarField, RawVectorField};
use ofgpu::models::{build_coupled, select_turbulence_model, CoupledLaminar, CoupledTurbulence};
use ofgpu::timescheme::DdtScheme;
use ofgpu::turbulence::FlowState;
use ofgpu::vof::{PhaseChangeModel, Vof, VofControls, VofProperties, VofThermal};
use ofgpu::vof_interface_heat::Kinetics;
use ofgpu::vof_interface_layer::SurfaceLayer;
use ofgpu::{fv, Gpu, GpuMesh, GpuScalarField, HostMesh, Result, Scalar, Vec3};

const SINGLE: bool = cfg!(feature = "single");
const MODELS: [&str; 3] = ["kEpsilon", "realizableKE", "kOmegaSST"];
/// Small, so that a float holds the few kelvin above it to its last digits; the
/// rates of Lee's model below are 1e5 1/s at 373 K.
const T_SAT: f64 = 1.0;
const RHO: [f64; 2] = [10.0, 1.0];
const CP: f64 = 1000.0;
const KAPPA: f64 = 0.1;
/// The cell, and the step of R1 and R2.
const H: f64 = 1e-5;
const DT: f64 = 1e-5;
/// Phase 1's `mu/rho`, small enough that nothing diffuses in R1.
const NU: f64 = 1e-12;

#[allow(clippy::unnecessary_cast)]
fn w64(x: Scalar) -> f64 {
    x as f64
}

fn wide(gpu: &Gpu, b: &ofgpu::DevBuf<Scalar>, n: usize) -> Result<Vec<f64>> {
    Ok(gpu.download(b)?.iter().take(n).map(|&v| w64(v)).collect())
}

/// Every row of one test: printed, and in f64 held at its end.
#[derive(Default)]
struct Rows(Vec<String>);

impl Rows {
    fn row(&mut self, what: &str, v: f64, tol: f64) {
        println!("[20.6] {what}: {v:.3e} (tol {tol:.0e})");
        if !(v <= tol) {
            println!("[20.6] MISSED: {what}: {v:.3e} > {tol:.0e}");
            self.0.push(format!("{what}: {v:.3e} > {tol:.0e}"));
        }
    }
    fn end(self) {
        assert!(SINGLE || self.0.is_empty(), "{:#?}", self.0);
    }
}

fn tight() -> SolverControls {
    SolverControls {
        tolerance: if SINGLE { 1e-7 } else { 1e-14 },
        rel_tol: 0.0,
        max_iter: if SINGLE { 100 } else { 500 },
        check_interval: 1,
        ..SolverControls::default()
    }
}

/// A line of `n` cells along x, held at x = 0 and open at the other end.
fn line(n: usize) -> Result<HostMesh> {
    let axis = |n: usize| GradedAxis { lo: 0.0, hi: (n as f64 * H) as Scalar, n, expansion: 1.0, two_sided: false };
    blockgen::build_mesh(&BlockSpec {
        x: axis(n),
        y: axis(1),
        z: axis(1),
        windows: Vec::new(),
        patch_name: BlockSpec::default().patch_name,
        patch_type: ["patch", "patch", "empty", "empty", "empty", "empty"].map(String::from),
        cyclic: Vec::new(),
    })
}

fn ps(ty: &str, v: Option<f64>) -> PatchFieldSpec {
    let value = v.map(|v| vec![v as Scalar]).unwrap_or_default();
    PatchFieldSpec { type_name: ty.into(), value, ..Default::default() }
}

fn raw(name: &str, ends: [PatchFieldSpec; 2], internal: Vec<f64>) -> RawScalarField {
    let internal = internal.iter().map(|v| *v as Scalar).collect();
    let mut raw = RawScalarField { name: name.into(), internal, ..Default::default() };
    let [lo, hi] = ends;
    for (i, p) in BlockSpec::default().patch_name.iter().enumerate() {
        let s = match i {
            0 => lo.clone(),
            1 => hi.clone(),
            _ => ps("empty", None),
        };
        raw.boundary.insert(p.clone(), s);
    }
    raw
}

/// 20.9's column: gas over the first quarter, held `hot` K above `T_sat` at
/// x = 0 and conducting to the liquid's surface, a straight line of T.
fn column<'m>(gpu: &Gpu, hm: &HostMesh, m: &'m GpuMesh, heat: bool, hot: f64, kappa: [f64; 2]) -> Result<Vof<'m>> {
    let mu = [NU * RHO[0], NU * RHO[1]].map(|v| v as Scalar);
    let [rho1, rho2] = RHO.map(|v| v as Scalar);
    let props = VofProperties { rho1, rho2, mu1: mu[0], mu2: mu[1], sigma: 0.0, g: Vec3::ZERO, c_alpha: 1.0 };
    let ctrl = VofControls {
        n_correctors: 2,
        u_solver: tight(),
        p_solver: SolverControls { solver: LinearSolverKind::PCG, precon: Preconditioner::Dic, ..tight() },
        sn_grad: fv::SnGradScheme::Uncorrected,
        ..VofControls::default()
    };
    let mut vof = Vof::new(gpu, hm, m, props, ctrl)?;
    vof.enable_energy(
        gpu,
        VofThermal {
            cp1: CP as Scalar,
            cp2: CP as Scalar,
            kappa1: kappa[0] as Scalar,
            kappa2: kappa[1] as Scalar,
            prt: 0.85,
            div_scheme: fv::DivScheme::Upwind,
            grad_t: fv::GradScheme::GAUSS,
            sn_grad: fv::SnGradScheme::Uncorrected,
            t_solver: tight(),
            marangoni: None,
        },
    )?;
    let (t_sat, latent_heat) = (T_SAT as Scalar, 1e5);
    vof.enable_phase_change(
        gpu,
        if heat {
            PhaseChangeModel::InterfaceHeat { t_sat, latent_heat, kinetics: Kinetics::Equilibrium, layer: SurfaceLayer::Resolved }
        } else {
            PhaseChangeModel::Lee { t_sat, latent_heat, r_evap: 268.0, r_cond: 268.0 }
        },
    )?;
    let zg = || ps("zeroGradient", None);
    let edge = (hm.n_cells / 4) as f64 * H;
    let x: Vec<f64> = hm.c.iter().map(|c| w64(c.x)).collect();
    let of = |f: &dyn Fn(f64) -> f64| x.iter().map(|x| f(*x)).collect::<Vec<_>>();
    let a = raw("alpha", [zg(), zg()], of(&|x| f64::from(u8::from(x > edge))));
    setup_scalar_field_with(gpu, vof.alpha_mut(), &a, hm, BcInputs::default())?;
    let p = raw("p_rgh", [zg(), ps("fixedValue", Some(0.0))], vec![0.0; x.len()]);
    setup_scalar_field_with(gpu, vof.p_rgh_mut(), &p, hm, BcInputs::default())?;
    let t = of(&|x| T_SAT + hot * (1.0 - x / edge).max(0.0));
    let t = raw("T", [ps("fixedValue", Some(T_SAT + hot)), zg()], t);
    setup_scalar_field_with(gpu, vof.temperature_mut().expect("on"), &t, hm, BcInputs::default())?;
    let mut u = RawVectorField { name: "U".into(), internal: vec![Vec3::ZERO], ..Default::default() };
    for (i, p) in BlockSpec::default().patch_name.iter().enumerate() {
        let ty = ["noSlip", "zeroGradient", "empty", "empty", "empty", "empty"][i];
        u.boundary.insert(p.clone(), ps(ty, None));
    }
    setup_vector_field_with(gpu, vof.u_mut(), &u, hm, BcInputs::default())?;
    vof.initialise_flux_from_velocity(gpu)?;
    vof.initialise(gpu)?;
    Ok(vof)
}

/// The time scale of the decay is a step or so; `k` far below `H^2/DT` per
/// second of `eps/k`, so that `nu_t` diffuses nothing.
const K0: f64 = 1e-4;
const RATE: f64 = 1e5;

fn dissipation(model: &str) -> (&'static str, f64) {
    if model == "kOmegaSST" { ("omega", RATE) } else { ("epsilon", RATE * K0) }
}

/// The closure, uniform and without walls. `bounded` and `still` are what
/// `VofRas::beside_phase_change` asks for and what it sets.
fn closure<'m>(
    gpu: &Gpu,
    hm: &HostMesh,
    m: &'m GpuMesh,
    model: &str,
    dt: f64,
    [bounded, still]: [bool; 2],
) -> Result<Box<dyn CoupledTurbulence + 'm>> {
    let dict = format!("simulationType RAS;\nRAS {{ model {model}; turbulence on; }}\n");
    let mut cc = CaseControls {
        nu: NU as Scalar,
        p_solver: tight(),
        momentum_transport: FoamDict::parse(&dict, "momentumTransport")?,
        model_name: model.to_string(),
        ..CaseControls::default()
    };
    cc.buoyancy.g = Vec3::ZERO;
    let t = &mut cc.turb;
    (t.steady, t.ddt, t.delta_t) = (false, DdtScheme::Euler, dt as Scalar);
    (t.k_relax, t.eps_relax) = (1.0, 1.0);
    (t.k_solver, t.epsilon_solver) = (tight(), tight());
    (t.bounded_convection, t.eps_bounded_convection, t.ignore_dilatation) = (bounded, bounded, still);
    let zg = || [ps("zeroGradient", None), ps("zeroGradient", None)];
    let (dn, d0) = dissipation(model);
    let calc = || ps("calculated", Some(0.0));
    let raws = [raw("k", zg(), vec![K0]), raw(dn, zg(), vec![d0]), raw("nut", [calc(), calc()], vec![0.0])];
    let wall = WallFaces::from_case(&raws[1], Some(&raws[2]), hm)?;
    let rough = NutRoughness::from_case(Some(&raws[2]), hm)?;
    let mut turb = build_coupled(gpu, hm, m, &cc, &select_turbulence_model(&cc)?, &wall, &rough)?;
    for (name, field) in turb.output_fields_mut() {
        let r = raws.iter().find(|r| r.name == name).expect("a field of the closure");
        setup_scalar_field(gpu, field, r, hm)?;
    }
    Ok(turb)
}

/// `[k, the dissipation field]` of a closure.
fn fields(gpu: &Gpu, turb: &dyn CoupledTurbulence, n: usize) -> Result<[Vec<f64>; 2]> {
    let all = turb.output_fields();
    let of = |k: bool| all.iter().find(|(f, _)| *f != "nut" && (*f == "k") == k).expect("both are fields");
    Ok([wide(gpu, &of(true).1.f, n)?, wide(gpu, &of(false).1.f, n)?])
}

/// One Euler step of a uniform `(k, d)`, as the closures' linearised sources
/// have it (SPEC-LIT 6.1, 40.5, 6.3 with F1 = 0), with the production of a
/// gradient `dU/dx = g` whose trace is taken out: `S^2 = G/nu_t = 4/3 g^2`.
fn law(model: &str, [k, d]: [f64; 2], g: f64, dt: f64) -> [f64; 2] {
    let s2 = 4.0 / 3.0 * g * g;
    let of = |rate: f64, source: f64, x: f64| (x / dt + source) / (1.0 / dt + rate);
    match model {
        "kEpsilon" => {
            let p = 0.09 * k * k / d * s2;
            let e = of(1.92 * d / k, 1.44 * d / k * p, d);
            [of(e / k, p, k), e]
        }
        "realizableKE" => {
            let eta = s2.sqrt() * k / d;
            let c1 = (eta / (eta + 5.0)).max(0.43);
            let e = of(1.9 * d / (k + (NU * d).sqrt()), c1 * s2.sqrt() * d, d);
            // C_mu is at most 1/A_0; this production is far below the bar.
            [of(e / k, 0.25 * k * k / d * s2, k), e]
        }
        _ => {
            let w = of(0.0828 * d, 0.44 * s2, d);
            [of(0.09 * w, (k / d * s2).min(0.9 * k * d), k), w]
        }
    }
}

/// The largest departure of each field from the law, relative, and the jump of
/// velocity in cells a step, after ten steps of the column.
fn decay(gpu: &Gpu, model: &str, heat: bool, how: [bool; 2]) -> Result<([f64; 2], f64)> {
    let hm = line(20)?;
    let m = GpuMesh::upload(gpu, &hm)?;
    let n = hm.n_cells;
    // The jump: far above rounding, and far below the bar what it leaves
    // beside the law, its square and, with realizableKE, whose production of
    // epsilon is linear in it, the diffusion of that production.
    let hot = if SINGLE { 0.04 } else { 3e-6 };
    let mut vof = column(gpu, &hm, &m, heat, hot, [KAPPA; 2])?;
    let mut turb = closure(gpu, &hm, &m, model, DT, how)?;
    turb.initialise(gpu, &FlowState::new(vof.u(), vof.phi(), NU as Scalar))?;
    let mut want = vec![[K0, dissipation(model).1]; n];
    let mut jump = 0.0_f64;
    for _ in 0..10 {
        vof.step_with_nut(gpu, DT as Scalar, turb.nut())?;
        turb.correct(gpu, &FlowState::new(vof.u(), vof.phi(), NU as Scalar), None)?;
        let u: Vec<f64> = gpu.download(&vof.u().f)?.iter().take(n).map(|u| w64(u.x)).collect();
        for (c, w) in want.iter_mut().enumerate() {
            let face = |a: usize, b: usize| 0.5 * (u[a] + u[b]);
            let lo = if c == 0 { 0.0 } else { face(c - 1, c) };
            let hi = if c + 1 == n { u[c] } else { face(c, c + 1) };
            *w = law(model, *w, (hi - lo) / H, DT);
            jump = jump.max(u[c].abs() * DT / H);
        }
    }
    let got = fields(gpu, &*turb, n)?;
    let off = |i: usize| (0..n).map(|c| (got[i][c] / want[c][i] - 1.0).abs()).fold(0.0, f64::max);
    Ok(([off(0), off(1)], jump))
}

/// **R1.**
#[test]
fn r1_the_surface_makes_no_turbulence() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let mut rows = Rows::default();
    let tol = if SINGLE { 1e-5 } else { 1e-10 };
    for model in MODELS {
        let diss = dissipation(model).0;
        for (heat, pc) in [(false, "Lee"), (true, "InterfaceHeat")] {
            for (how, what) in [([false, true], "unbounded"), ([true, false], "the dilatation in the sources")] {
                let ([k, d], _) = decay(&gpu, model, heat, how)?;
                println!("[20.6] R1 {model}, {pc}, {what}: k off by {k:.2e}, {diss} by {d:.2e}");
            }
            let ([k, d], jump) = decay(&gpu, model, heat, [true, true])?;
            println!("[20.6] R1 {model}, {pc}: the surface moves the liquid {jump:.2e} cells a step");
            assert!(jump > 1e1 * tol, "nothing evaporated: {jump:e}");
            rows.row(&format!("R1 {model}, {pc}: k against its decay"), k, tol);
            rows.row(&format!("R1 {model}, {pc}: {diss} against its decay"), d, tol);
        }
    }
    rows.end();
    Ok(())
}

/// **R2.**
#[test]
fn r2_a_uniform_eddy_viscosity_is_a_conductivity() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let mut rows = Rows::default();
    let tol = if SINGLE { 1e-5 } else { 1e-9 };
    let hm = line(40)?;
    let m = GpuMesh::upload(&gpu, &hm)?;
    let n = hm.n_cells;
    let nu_t = 1.7e-4;
    let mut nut = GpuScalarField::zeros(&gpu, &m, "nut")?;
    gpu.write(&mut nut.f, &vec![nu_t as Scalar; n])?;
    gpu.write(&mut nut.bf, &vec![nu_t as Scalar; hm.n_boundary_faces])?;
    let raised = RHO.map(|rho| KAPPA + rho * CP * nu_t / 0.85);
    for (heat, pc) in [(false, "Lee"), (true, "InterfaceHeat")] {
        // alpha, T, the evaporated mass per unit area.
        let run = |kappa: [f64; 2], with: bool| -> Result<(Vec<f64>, Vec<f64>, f64)> {
            let mut vof = column(&gpu, &hm, &m, heat, 10.0, kappa)?;
            let start = w64(vof.phase_volume(&gpu)?);
            let mut left = 0.0;
            for _ in 0..50 {
                if with {
                    vof.step_with_nut(&gpu, DT as Scalar, &nut)?;
                } else {
                    vof.step(&gpu, DT as Scalar)?;
                }
                let rate = wide(&gpu, vof.mass_transfer_rate().expect("on"), n)?;
                left -= DT * H * rate.iter().sum::<f64>();
            }
            assert!(w64(vof.phase_volume(&gpu)?) != start, "nothing moved");
            Ok((wide(&gpu, &vof.alpha().f, n)?, wide(&gpu, &vof.temperature().expect("on").f, n)?, left))
        };
        let (a, t, mass) = run([KAPPA; 2], true)?;
        let (a1, t1, mass1) = run(raised, false)?;
        let (.., laminar) = run([KAPPA; 2], false)?;
        println!("[20.6] R2 {pc}: evaporated {mass:.6e} kg/m^2, {laminar:.6e} without nu_t");
        assert!(mass > 1.2 * laminar && laminar > 0.0, "{pc}: nu_t carries no heat");
        let most = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
        rows.row(&format!("R2 {pc}: T, of the 10 K"), most(&t, &t1) / 10.0, tol);
        rows.row(&format!("R2 {pc}: alpha"), most(&a, &a1), tol);
        rows.row(&format!("R2 {pc}: evaporated mass"), (mass / mass1 - 1.0).abs(), tol);
    }
    rows.end();
    Ok(())
}

/// **R3.**
#[test]
fn r3_a_model_takes_the_step_it_is_given() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let mut rows = Rows::default();
    let tol = if SINGLE { 1e-6 } else { 1e-12 };
    let hm = line(4)?;
    let m = GpuMesh::upload(&gpu, &hm)?;
    let (n, nu) = (hm.n_cells, NU as Scalar);
    let vof = column(&gpu, &hm, &m, true, 0.0, [KAPPA; 2])?;
    let still = FlowState::new(vof.u(), vof.phi(), nu);
    for model in MODELS {
        let run = |steps: &[f64], set: bool| -> Result<[Vec<f64>; 2]> {
            let mut turb = closure(&gpu, &hm, &m, model, DT, [true, true])?;
            turb.initialise(&gpu, &still)?;
            for dt in steps {
                if set {
                    turb.set_delta_t(*dt as Scalar)?;
                }
                turb.correct(&gpu, &still, None)?;
            }
            fields(&gpu, &*turb, n)
        };
        let steps = [0.5, 1.7, 0.3, 1.2, 1.2, 0.05].map(|x| x * DT);
        let want = steps.iter().fold([K0, dissipation(model).1], |s, dt| law(model, s, 0.0, *dt));
        let got = run(&steps, true)?;
        let off = |i: usize| got[i].iter().map(|v| (v / want[i] - 1.0).abs()).fold(0.0, f64::max);
        rows.row(&format!("R3 {model}: k over changing steps"), off(0), tol);
        rows.row(&format!("R3 {model}: {} over changing steps", dissipation(model).0), off(1), tol);
        let kept = run(&steps, false)?[0][0] / want[0] - 1.0;
        println!("[20.6] R3 {model}: k off by {:.2e} with the constructed step", kept.abs());
        assert_eq!(run(&[DT; 6], true)?, run(&[DT; 6], false)?, "{model}: an equal step moved a bit");
    }
    let mut turb = closure(&gpu, &hm, &m, "kEpsilon", DT, [true, true])?;
    assert!(turb.set_delta_t(0.0).is_err());
    let e = CoupledLaminar::new(&gpu, &m)?.set_delta_t(1.0).expect_err("the default refuses").to_string();
    assert!(e.contains("laminar") && e.contains("SPEC-LIT 20.6"), "{e}");
    rows.end();
    Ok(())
}
