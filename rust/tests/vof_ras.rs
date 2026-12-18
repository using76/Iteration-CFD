// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT 20.6 (T20-VOF-03) - the RAS closures in the VOF mixture, through
//! the public API, in BOTH builds. A channel full of phase 1 (`alpha = 1`
//! everywhere, `rho1 = 1000`) run by `Vof::step_with_nut` and a model must
//! reproduce the single-phase incompressible PISO solver (`Simple`,
//! transient) running the same model on the same mesh: kEpsilon,
//! realizableKE and kOmegaSST, rows U, p, phi, k, the dissipation field,
//! nut and alpha. The tolerance is class R (docs/17 §5.1, D-F32-1) at 1e-9,
//! fixed before anything was measured; under `single` a row above it is
//! printed as MISSED and the test goes on. Two controls show the match is
//! not a coincidence: the laminar single-phase run (N1) and the turbulent
//! one with the transpose stress switched off (N2). A machine without a card
//! passes vacuously, the convention of `tests/bc_inlets.rs`.
//!
//! No GPL-licensed source was consulted.

use ofgpu::blockgen::{self, BlockSpec, GradedAxis};
use ofgpu::field_setup::{
    setup_scalar_field, setup_scalar_field_with, setup_vector_field_with, BcInputs, NutRoughness,
    WallFaces,
};
use ofgpu::io::case::{CaseControls, SolverControls};
use ofgpu::io::dict::FoamDict;
use ofgpu::io::fields::{PatchFieldSpec, RawScalarField, RawVectorField};
use ofgpu::models::{build_coupled, select_turbulence_model, CoupledTurbulence};
use ofgpu::momentum::{BuoyancyCoeffs, MomentumControls};
use ofgpu::pressure::{PbicgstabBackend, PressureBackend, SystemProbe};
use ofgpu::simple::{Simple, SimpleControls};
use ofgpu::timescheme::DdtScheme;
use ofgpu::turbulence::FlowState;
use ofgpu::vof::{Vof, VofControls, VofProperties};
use ofgpu::{fv, BcKind, Gpu, GpuMesh, HostMesh, Result, Scalar, Vec3};

/// Class R (docs/17 §5.1, D-F32-1): `t` in the f64 build; under `single`
/// `max(t, min(t*2^29, 1e-5))` - 1e-9 -> 1e-5.
const fn roundoff_tol(t: f64) -> f64 {
    if cfg!(feature = "single") {
        let scaled = t * 536870912.0;
        let capped = if scaled < 1e-5 { scaled } else { 1e-5 };
        if t > capped { t } else { capped }
    } else {
        t
    }
}

/// The build's `Scalar` widened to f64.
#[allow(clippy::useless_conversion)]
fn w64(x: Scalar) -> f64 {
    x as f64
}

const DT: Scalar = 0.025;
const N_STEPS: usize = 40;

/// A uniform block, every patch typed by the caller.
fn box_spec(n: [usize; 3], lo: [Scalar; 3], hi: [Scalar; 3], types: [&str; 6]) -> BlockSpec {
    let axis = |lo: Scalar, hi: Scalar, n: usize| GradedAxis {
        lo,
        hi,
        n,
        expansion: 1.0,
        two_sided: false,
    };
    BlockSpec {
        x: axis(lo[0], hi[0], n[0]),
        y: axis(lo[1], hi[1], n[1]),
        z: axis(lo[2], hi[2], n[2]),
        windows: Vec::new(),
        patch_name: BlockSpec::default().patch_name,
        patch_type: types.map(String::from),
        cyclic: Vec::new(),
    }
}

/// A patch entry carrying nothing but its type.
fn ps(ty: &str) -> PatchFieldSpec {
    PatchFieldSpec {
        type_name: ty.into(),
        ..Default::default()
    }
}

/// A patch entry of type `ty` with a uniform `value`.
fn pv(ty: &str, v: Scalar) -> PatchFieldSpec {
    let mut s = ps(ty);
    s.value = vec![v];
    s
}

/// The linear solves at round-off: 1e-14, relTol 0, maxIter 500, every
/// iteration checked. Under `single` the target is 1e-6 in 100 - an input
/// control, not a gate tolerance (SPEC-LIT 141.9's raw float floor; the
/// tolerance of `distflow::cavity_controls`, the cap of `dvd_controls`): a
/// float PBiCGStab driven past its floor degenerates, and 118.4's refinement
/// carries the accuracy. 1e-6 in 300 was tried first: the kEpsilon
/// single-phase run went NaN at step 14 of 40.
fn tight() -> SolverControls {
    SolverControls {
        tolerance: if cfg!(feature = "single") { 1e-6 } else { 1e-14 },
        rel_tol: 0.0,
        max_iter: if cfg!(feature = "single") { 100 } else { 500 },
        check_interval: 1,
        ..SolverControls::default()
    }
}

/// Laminar: zero eddy viscosity with `calculated` boundary values.
fn laminar_nut(gpu: &Gpu, hm: &HostMesh, gm: &GpuMesh) -> Result<ofgpu::GpuScalarField> {
    let mut nut = ofgpu::GpuScalarField::zeros(gpu, gm, "nut")?;
    gpu.write(&mut nut.bc_kind, &vec![BcKind::Calculated as i32; hm.n_boundary_faces])?;
    Ok(nut)
}

/// A uniform T at `t` on every cell and boundary face, zeroGradient.
fn uniform_t(gpu: &Gpu, gm: &GpuMesh, t: Scalar) -> Result<ofgpu::GpuScalarField> {
    let mut f = ofgpu::GpuScalarField::zeros(gpu, gm, "T")?;
    gpu.write(&mut f.f, &vec![t; gm.n_cells])?;
    gpu.write(&mut f.bc_kind, &vec![BcKind::ZeroGradient as i32; gm.n_boundary_faces])?;
    let k = ofgpu::field_ops::FieldKernels::new(gpu)?;
    ofgpu::field_ops::correct_boundary_conditions(gpu, &k, &mut f, gm)?;
    Ok(f)
}

/// A raw scalar field of the given name, one uniform internal value, the
/// given patch entries.
fn raw_scalar(name: &str, boundary: Vec<(&str, PatchFieldSpec)>, internal: Scalar) -> RawScalarField {
    let mut raw = RawScalarField {
        name: name.into(),
        ..Default::default()
    };
    for (p, s) in boundary {
        raw.boundary.insert(p.into(), s);
    }
    raw.internal = vec![internal];
    raw
}

/// A raw vector field named U, one uniform internal value, the given patch
/// entries.
fn raw_u(boundary: Vec<(&str, PatchFieldSpec)>, internal: Vec3) -> RawVectorField {
    let mut raw = RawVectorField {
        name: "U".into(),
        ..Default::default()
    };
    for (p, s) in boundary {
        raw.boundary.insert(p.into(), s);
    }
    raw.internal = vec![internal];
    raw
}

// ==========================================================================
//  The channel, its fluids and its fields (§5.1 of the brief)
// ==========================================================================

/// 40 x 16 x 1 over [0,2] x [0,0.2] x [0,0.05]: inlet xMin, outlet xMax,
/// walls yMin/yMax, empty zMin/zMax.
fn channel(gpu: &Gpu) -> Result<(HostMesh, GpuMesh)> {
    let hm = blockgen::build_mesh(&box_spec(
        [40, 16, 1],
        [0.0, 0.0, 0.0],
        [2.0, 0.2, 0.05],
        ["patch", "patch", "wall", "wall", "empty", "empty"],
    ))?;
    let gm = GpuMesh::upload(gpu, &hm)?;
    Ok((hm, gm))
}

fn props() -> VofProperties {
    VofProperties {
        rho1: 1000.0,
        rho2: 1.0,
        mu1: 1e-3,
        mu2: 1.8e-5,
        sigma: 0.0,
        g: Vec3::ZERO,
        c_alpha: 1.0,
    }
}

/// Phase 1's kinematic viscosity, the one value both solvers and both
/// models see.
fn nu() -> Scalar {
    let p = props();
    p.mu1 / p.rho1
}

/// `[xMin, xMax, yMin, yMax]` entries plus the two empties.
fn six(inlet: PatchFieldSpec, outlet: PatchFieldSpec, wall: PatchFieldSpec) -> Vec<(&'static str, PatchFieldSpec)> {
    vec![
        ("xMin", inlet),
        ("xMax", outlet),
        ("yMin", wall.clone()),
        ("yMax", wall),
        ("zMin", ps("empty")),
        ("zMax", ps("empty")),
    ]
}

fn raw_alpha() -> RawScalarField {
    raw_scalar("alpha", six(pv("fixedValue", 1.0), ps("zeroGradient"), ps("zeroGradient")), 1.0)
}

fn raw_velocity() -> RawVectorField {
    let mut inlet = ps("fixedValue");
    inlet.value_v = vec![Vec3::new(1.0, 0.0, 0.0)];
    raw_u(six(inlet, ps("zeroGradient"), ps("noSlip")), Vec3::new(1.0, 0.0, 0.0))
}

fn raw_pressure(name: &str) -> RawScalarField {
    raw_scalar(name, six(ps("zeroGradient"), pv("fixedValue", 0.0), ps("zeroGradient")), 0.0)
}

/// The dissipation field's name and its uniform value.
fn dissipation(model: &str) -> (&'static str, Scalar) {
    if model == "kOmegaSST" {
        ("omega", 8.0)
    } else {
        ("epsilon", 2.7e-3)
    }
}

/// `k`, the dissipation field and `nut`, raw.
fn raw_turbulence(model: &str) -> (RawScalarField, RawScalarField, RawScalarField) {
    let k = 3.75e-3;
    let (dn, dv) = dissipation(model);
    let dwall = if dn == "omega" { "omegaWallFunction" } else { "epsilonWallFunction" };
    let raw_k = raw_scalar("k", six(pv("fixedValue", k), ps("zeroGradient"), pv("kqRWallFunction", k)), k);
    let raw_d = raw_scalar(dn, six(pv("fixedValue", dv), ps("zeroGradient"), pv(dwall, dv)), dv);
    let raw_nut = raw_scalar(
        "nut",
        six(pv("calculated", 0.0), pv("calculated", 0.0), pv("nutkWallFunction", 0.0)),
        0.0,
    );
    (raw_k, raw_d, raw_nut)
}

/// The models' case controls, one per run.
fn case_controls(model: &str) -> Result<CaseControls> {
    let mut cc = CaseControls {
        nu: nu(),
        p_solver: tight(),
        momentum_transport: FoamDict::parse(
            &format!("simulationType RAS;\nRAS {{ model {model}; turbulence on; }}\n"),
            "momentumTransport",
        )?,
        model_name: model.to_string(),
        ..CaseControls::default()
    };
    cc.buoyancy.g = Vec3::ZERO;
    cc.turb.steady = false;
    cc.turb.ddt = DdtScheme::Euler;
    cc.turb.delta_t = DT;
    cc.turb.k_relax = 1.0;
    cc.turb.eps_relax = 1.0;
    cc.turb.k_solver = tight();
    cc.turb.epsilon_solver = tight();
    cc.turb.sn_grad = fv::SnGradScheme::Uncorrected;
    Ok(cc)
}

/// The model, built on `hm`/`gm`, its three fields set up from the raws.
fn build_model<'m>(
    gpu: &Gpu,
    hm: &HostMesh,
    gm: &'m GpuMesh,
    model: &str,
) -> Result<Box<dyn CoupledTurbulence + 'm>> {
    let cc = case_controls(model)?;
    let selection = select_turbulence_model(&cc)?;
    let (raw_k, raw_d, raw_nut) = raw_turbulence(model);
    let wall = WallFaces::from_case(&raw_d, Some(&raw_nut), hm)?;
    let rough = NutRoughness::from_case(Some(&raw_nut), hm)?;
    let mut turb = build_coupled(gpu, hm, gm, &cc, &selection, &wall, &rough)?;
    for (name, field) in turb.output_fields_mut() {
        let raw = match name {
            "k" => &raw_k,
            "nut" => &raw_nut,
            _ => &raw_d,
        };
        setup_scalar_field(gpu, field, raw, hm)?;
    }
    Ok(turb)
}

/// What one run leaves, widened to f64, internal cells only except `phi`.
struct Outcome {
    u: Vec<[f64; 3]>,
    /// `p` for `Simple`, `p_rgh / rho1` for VOF.
    p: Vec<f64>,
    /// Internal faces then boundary faces.
    phi: Vec<f64>,
    /// `(name, internal values)` for k, the dissipation field and nut.
    turb: Vec<(String, Vec<f64>)>,
    /// `max |alpha - 1|`; zero for `Simple`.
    alpha: f64,
}

fn harvest(
    gpu: &Gpu,
    n: usize,
    u: &ofgpu::GpuVectorField,
    p: &ofgpu::GpuScalarField,
    p_scale: f64,
    phi: &ofgpu::GpuSurfaceScalarField,
    turb: Option<&dyn CoupledTurbulence>,
) -> Result<Outcome> {
    let uf = gpu.download(&u.f)?;
    let pf = gpu.download(&p.f)?;
    let mut phis: Vec<f64> = gpu.download(&phi.f)?.iter().map(|x| w64(*x)).collect();
    phis.extend(gpu.download(&phi.bf)?.iter().map(|x| w64(*x)));
    let mut fields = Vec::new();
    if let Some(t) = turb {
        for (name, f) in t.output_fields() {
            let v = gpu.download(&f.f)?;
            fields.push((name.to_string(), v[..n].iter().map(|x| w64(*x)).collect()));
        }
    }
    Ok(Outcome {
        u: uf[..n].iter().map(|v| [w64(v.x), w64(v.y), w64(v.z)]).collect(),
        p: pf[..n].iter().map(|x| w64(*x) / p_scale).collect(),
        phi: phis,
        turb: fields,
        alpha: 0.0,
    })
}

// ==========================================================================
//  The two runs
// ==========================================================================

/// A run's 40 steps: the outcome, or the step (counted from 1) whose error
/// stopped it. Setup errors are not this: they stay `Err` of the outer
/// `Result` in both builds.
type Run = std::result::Result<Outcome, (usize, ofgpu::Error)>;

/// The VOF run: `alpha = 1` everywhere, `step_with_nut`, then the model.
fn run_vof(gpu: &Gpu, model: &str) -> Result<Run> {
    let (hm, gm) = channel(gpu)?;
    let ctrl = VofControls {
        delta_t: DT,
        n_correctors: 2,
        n_non_orth_correctors: 0,
        momentum_predictor: true,
        u_relax: 1.0,
        div_scheme: fv::DivScheme::Upwind,
        grad_u: fv::GradScheme::GAUSS,
        grad_p: fv::GradScheme::GAUSS,
        grad_alpha: fv::GradScheme::GAUSS,
        sn_grad: fv::SnGradScheme::Uncorrected,
        u_solver: tight(),
        p_solver: tight(),
        ..VofControls::default()
    };
    let mut vof = Vof::new(gpu, &hm, &gm, props(), ctrl)?;
    setup_scalar_field_with(gpu, vof.alpha_mut(), &raw_alpha(), &hm, BcInputs::default())?;
    setup_vector_field_with(gpu, vof.u_mut(), &raw_velocity(), &hm, BcInputs::default())?;
    setup_scalar_field_with(gpu, vof.p_rgh_mut(), &raw_pressure("p_rgh"), &hm, BcInputs::default())?;
    vof.initialise_flux_from_velocity(gpu)?;
    vof.initialise(gpu)?;

    let mut turb = build_model(gpu, &hm, &gm, model)?;
    turb.initialise(gpu, &FlowState::new(vof.u(), vof.phi(), nu()))?;
    for s in 0..N_STEPS {
        let r = vof
            .step_with_nut(gpu, DT, turb.nut())
            .and_then(|_| turb.correct(gpu, &FlowState::new(vof.u(), vof.phi(), nu()), None));
        if let Err(e) = r {
            return Ok(Err((s + 1, e)));
        }
    }

    let mut out = harvest(
        gpu,
        hm.n_cells,
        vof.u(),
        vof.p_rgh(),
        w64(props().rho1),
        vof.phi(),
        Some(turb.as_ref()),
    )?;
    let a = gpu.download(&vof.alpha().f)?;
    out.alpha = a[..hm.n_cells].iter().fold(0.0f64, |w, x| {
        let d = (w64(*x) - 1.0).abs();
        if d.is_nan() || w.is_nan() { f64::NAN } else { w.max(d) }
    });
    Ok(Ok(out))
}

/// The single-phase transient PISO run: `model` `None` is laminar (a zero
/// `nut`, no model), `stress` is `variable_viscosity_stress`. The starting
/// flux is VOF's, copied bit for bit.
fn run_simple(gpu: &Gpu, model: Option<&str>, stress: bool) -> Result<Run> {
    let (hm, gm) = channel(gpu)?;

    // VOF's starting flux, exactly as `run_vof` makes it.
    let start_phi = {
        let ctrl = VofControls {
            delta_t: DT,
            u_solver: tight(),
            p_solver: tight(),
            sn_grad: fv::SnGradScheme::Uncorrected,
            ..VofControls::default()
        };
        let mut vof = Vof::new(gpu, &hm, &gm, props(), ctrl)?;
        setup_scalar_field_with(gpu, vof.alpha_mut(), &raw_alpha(), &hm, BcInputs::default())?;
        setup_vector_field_with(gpu, vof.u_mut(), &raw_velocity(), &hm, BcInputs::default())?;
        setup_scalar_field_with(gpu, vof.p_rgh_mut(), &raw_pressure("p_rgh"), &hm, BcInputs::default())?;
        vof.initialise_flux_from_velocity(gpu)?;
        vof.initialise(gpu)?;
        (gpu.download(&vof.phi().f)?, gpu.download(&vof.phi().bf)?)
    };

    let ctrl = SimpleControls {
        momentum: MomentumControls {
            nu: nu(),
            u_solver: tight(),
            u_relax: 1.0,
            div_scheme: fv::DivScheme::Upwind,
            bounded_convection: false,
            grad_scheme: fv::GradScheme::GAUSS,
            sn_grad: fv::SnGradScheme::Uncorrected,
            n_non_orth_correctors: 0,
            ddt: DdtScheme::Euler,
            steady: false,
            delta_t: DT,
            variable_viscosity_stress: stress,
            ..MomentumControls::default()
        },
        p_solver: tight(),
        p_relax: 1.0,
        n_non_orth_correctors: 0,
        n_correctors: 2,
        n_outer_correctors: 1,
        momentum_predictor: true,
        ..SimpleControls::default()
    };
    let mut sim = Simple::new(
        gpu,
        &hm,
        &gm,
        ctrl,
        BuoyancyCoeffs {
            g: Vec3::ZERO,
            t_ref: 300.0,
            ..BuoyancyCoeffs::default()
        },
    )?;
    setup_vector_field_with(gpu, sim.u_mut(), &raw_velocity(), &hm, BcInputs::default())?;
    setup_scalar_field_with(gpu, sim.p_mut(), &raw_pressure("p"), &hm, BcInputs::default())?;
    sim.initialise(gpu)?;
    gpu.write(&mut sim.phi_mut().f, &start_phi.0)?;
    gpu.write(&mut sim.phi_mut().bf, &start_phi.1)?;

    let t = uniform_t(gpu, &gm, 300.0)?;
    let mut backend = PbicgstabBackend::new(ctrl.p_solver);
    backend.setup(gpu, &hm, &gm, &SystemProbe::default())?;

    let mut turb = match model {
        Some(m) => {
            let mut turb = build_model(gpu, &hm, &gm, m)?;
            turb.initialise(gpu, &sim.flow_state())?;
            Some(turb)
        }
        None => None,
    };
    let lam = laminar_nut(gpu, &hm, &gm)?;
    for s in 0..N_STEPS {
        let r = sim.begin_time_step(gpu, DT).and_then(|_| match turb.as_mut() {
            Some(tb) => sim
                .solve_step(gpu, &mut backend, tb.nut(), &t)
                .and_then(|_| tb.correct(gpu, &sim.flow_state(), None).map(|_| ())),
            None => sim.solve_step(gpu, &mut backend, &lam, &t).map(|_| ()),
        });
        if let Err(e) = r {
            return Ok(Err((s + 1, e)));
        }
    }
    Ok(Ok(harvest(gpu, hm.n_cells, sim.u(), sim.p(), 1.0, sim.phi(), turb.as_deref())?))
}

// ==========================================================================
//  The measure
// ==========================================================================

/// `max |a - b| / max(max |b|, 1e-300)`, NaN in, NaN out.
fn rel(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "the two runs' arrays differ in length");
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        let d = (x - y).abs();
        if d.is_nan() || num.is_nan() {
            num = f64::NAN;
        } else {
            num = num.max(d);
        }
        den = den.max(y.abs());
    }
    num / den.max(1e-300)
}

/// The vector row: the magnitude of the difference against the largest
/// magnitude of `b`.
fn rel_u(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    assert_eq!(a.len(), b.len(), "the two runs' arrays differ in length");
    let mag = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        let d = mag([x[0] - y[0], x[1] - y[1], x[2] - y[2]]);
        num = if d.is_nan() || num.is_nan() { f64::NAN } else { num.max(d) };
        den = den.max(mag(*y));
    }
    num / den.max(1e-300)
}

/// Every row of one model's pair, printed and judged. Returns `d_U`.
fn gate(model: &str, v: &Outcome, s: &Outcome) -> f64 {
    let tol = roundoff_tol(1e-9);
    let mut rows: Vec<(String, f64)> = vec![
        ("U".to_string(), rel_u(&v.u, &s.u)),
        ("p".to_string(), rel(&v.p, &s.p)),
        ("phi".to_string(), rel(&v.phi, &s.phi)),
    ];
    for (name, vals) in &v.turb {
        let other = &s.turb.iter().find(|(n, _)| n == name).expect("the same model's field").1;
        rows.push((name.clone(), rel(vals, other)));
    }
    rows.push(("alpha".to_string(), v.alpha));
    let mut missed = Vec::new();
    for (row, d) in &rows {
        println!("[20.6] {model} {row}: d = {d:.3e} (tol {tol:e})");
        if !(*d <= tol) {
            missed.push(format!("{row} {d:.3e}"));
            if cfg!(feature = "single") {
                println!("[20.6] MISSED: {model} {row} single build: {d:.3e} > {tol:e}");
            }
        }
    }
    if !cfg!(feature = "single") {
        assert!(missed.is_empty(), "[20.6] {model}: rows above {tol:e}: {missed:?}");
    }
    rows[0].1
}

/// A run whose stepping stopped: an error in the f64 build; under `single` a
/// STOPPED line and `None`, so the test goes on (CODER-RULES 8: an
/// unconverged solve is reported, not hidden and not fatal). Only the 40-step
/// loop reaches here: a setup error is `Err` of `run` and fails both builds.
fn or_stopped(model: &str, what: &str, run: Run) -> Result<Option<Outcome>> {
    match run {
        Ok(v) => Ok(Some(v)),
        Err((s, e)) if cfg!(feature = "single") => {
            println!(
                "[20.6] STOPPED: {model} single build: the {what} run stopped at step {s} of \
                 {N_STEPS}: {e}"
            );
            Ok(None)
        }
        Err((_, e)) => Err(e),
    }
}

fn alpha_one(model: &str) -> Result<f64> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(0.0) };
    let Some(v) = or_stopped(model, "VOF", run_vof(&gpu, model)?)? else { return Ok(f64::NAN) };
    let Some(s) = or_stopped(model, "single-phase", run_simple(&gpu, Some(model), true)?)? else {
        return Ok(f64::NAN);
    };
    Ok(gate(model, &v, &s))
}

// ==========================================================================
//  G1-G4
// ==========================================================================

#[test]
fn alpha_one_k_epsilon_matches_single_phase_piso() -> Result<()> {
    alpha_one("kEpsilon").map(|_| ())
}

#[test]
fn alpha_one_realizable_ke_matches_single_phase_piso() -> Result<()> {
    alpha_one("realizableKE").map(|_| ())
}

#[test]
fn alpha_one_k_omega_sst_matches_single_phase_piso() -> Result<()> {
    alpha_one("kOmegaSST").map(|_| ())
}

/// N1: the eddy viscosity is not negligible here - the laminar single-phase
/// run is far away. N2: the transpose stress is not negligible either - the
/// turbulent single-phase run without it is far away against the gate.
#[test]
fn the_match_is_not_a_coincidence() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let tol = roundoff_tol(1e-9);
    let m = "kEpsilon";
    let Some(v) = or_stopped(m, "VOF", run_vof(&gpu, m)?)? else { return Ok(()) };
    let Some(s_pair) = or_stopped(m, "single-phase", run_simple(&gpu, Some(m), true)?)? else { return Ok(()) };
    let Some(s_lam) = or_stopped(m, "laminar single-phase", run_simple(&gpu, None, true)?)? else { return Ok(()) };
    let Some(s_n2) = or_stopped(m, "no-stress single-phase", run_simple(&gpu, Some(m), false)?)? else {
        return Ok(());
    };
    let pair = rel_u(&v.u, &s_pair.u);
    let n1 = rel_u(&v.u, &s_lam.u);
    let n2 = rel_u(&v.u, &s_n2.u);
    let bar = 10.0 * tol.max(pair);
    println!("[20.6] kEpsilon N1 (Simple laminar): d_U = {n1:.3e} (must exceed 1e-3)");
    println!("[20.6] kEpsilon N2 (Simple RAS, no transpose stress): d_U = {n2:.3e} (must exceed {bar:.3e}; G1 pair {pair:.3e})");
    assert!(n1 > 1e-3, "[20.6] N1: d_U = {n1:e} - the eddy viscosity changed nothing");
    if !(n2 > bar) {
        if cfg!(feature = "single") {
            println!("[20.6] MISSED: kEpsilon N2 single build: {n2:.3e} <= {bar:.3e}");
        } else {
            panic!("[20.6] N2: d_U = {n2:e} <= {bar:e} - the transpose stress changed nothing");
        }
    }
    Ok(())
}

