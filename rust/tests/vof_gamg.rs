// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT 20.10 (T20-VOF-07) - the `p_rgh` solve by the native GAMG of
//! SPEC-LIT 141, through the public API, in BOTH builds. Each gate runs one
//! fixture four times from the same initial state, differing only in the
//! `p_rgh` controls: PCG + DIC (P), `solver GAMG` (G) and PCG + `preconditioner
//! GAMG` (Gp) at 1e-11, relTol 0, maxIter 2000, against PCG + DIC at 1e-13
//! (1e-12 on G-B's sealed box), maxIter 20000 (R, the reference). The brief's
//! 1e-9 and 1e-13 are the first run, recorded in SPEC-LIT 20.10: at 1e-9 the
//! third corrector began below the tolerance and did nothing in 4 to 17 of the
//! 25 steps, so `e_P` measured which correctors iterated (G-C's `e_P^p_rgh`
//! rose from 4.7115e-10 to 6.5265e-10 when the tolerance went to 1e-10) and
//! G-C's `e_Gp^p_rgh` missed; G-B's R at 1e-13 iterated past what its pinned
//! system reaches and sat 1.9e-8 from P, G and Gp alike. The inputs moved,
//! not the bar:
//!
//! * G-A - an open-tank dam break (30 x 18 cells);
//! * G-B - Gate 87-W's sealed Marangoni box (64 x 64 cells, pinned `p_rgh`);
//! * G-C - G-A with the energy equation and a prescribed eddy viscosity;
//! * G-D - G-A with Merkle cavitation (VOF-05's wiring values).
//!
//! Row A (class P, f64): for each field `e_G <= 10 e_P + roundoff_tol(1e-12)`
//! and the same for Gp - GAMG at the case's tolerance lands as close to the
//! converged answer as PCG at the same tolerance does, to a factor of ten.
//! Under `single` every solve runs at the house single input (1e-6 in at most
//! 100 sweeps) and Row A prints, not gated: P and R then stop at the same f32
//! floor, so `e_P` measures nothing. Row D (both builds): every run
//! completes, every field is finite, G and Gp build once and re-gather at
//! least once. The cost lines are printed, not gated; the GPU is shared, so
//! their timings are indicative. Every row prints; a miss prints `[20.10]
//! MISSED` and fails the test after its last row (the convention of
//! `tests/vof_energy.rs` and `tests/vof_phase_change.rs`). A machine without
//! a card passes vacuously.
//!
//! No GPL-licensed source was consulted.

use std::time::Instant;

use ofgpu::blockgen::{self, BlockSpec, GradedAxis};
use ofgpu::field_setup::{setup_scalar_field_with, setup_vector_field_with, BcInputs};
use ofgpu::io::case::{LinearSolverKind, Preconditioner, SolverControls};
use ofgpu::io::fields::{PatchFieldSpec, RawScalarField, RawVectorField};
use ofgpu::marangoni::MarangoniModel;
use ofgpu::vof::{PhaseChangeModel, Vof, VofControls, VofProperties, VofThermal};
use ofgpu::{fv, BcKind, Gpu, GpuMesh, HostMesh, Label, Result, Scalar, Vec3};

/// Class R (docs/17 §5.1, D-F32-1): `t` in the f64 build; under `single`
/// `max(t, min(t*2^29, 1e-5))`.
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

/// The linear solves at round-off: 1e-14, relTol 0, maxIter 500. Under
/// `single` 1e-6 in at most 100 sweeps - an input control, not a gate
/// tolerance (as `tests/vof_energy.rs` sets it).
fn tight() -> SolverControls {
    SolverControls {
        tolerance: if cfg!(feature = "single") { 1e-6 } else { 1e-14 },
        rel_tol: 0.0,
        max_iter: if cfg!(feature = "single") { 100 } else { 500 },
        check_interval: 1,
        ..SolverControls::default()
    }
}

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

/// A `fixedValue` patch entry with a uniform value.
fn fixed_value(v: Scalar) -> PatchFieldSpec {
    let mut s = ps("fixedValue");
    s.value = vec![v];
    s
}

/// A vector `fixedValue` patch entry with a uniform value.
fn fixed_value_v(v: Vec3) -> PatchFieldSpec {
    let mut s = ps("fixedValue");
    s.value_v = vec![v];
    s
}

/// A raw scalar field: the given patch entries and one value per cell.
fn raw_scalar(name: &str, boundary: Vec<(&str, PatchFieldSpec)>, internal: Vec<Scalar>) -> RawScalarField {
    let mut raw = RawScalarField {
        name: name.into(),
        ..Default::default()
    };
    for (p, s) in boundary {
        raw.boundary.insert(p.into(), s);
    }
    raw.internal = internal;
    raw
}

/// A raw vector field named U, one uniform internal value.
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

/// The four runs of a gate, differing only in `p_rgh`'s controls.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Run {
    P,
    G,
    Gp,
    R,
}

const RUNS: [Run; 4] = [Run::P, Run::G, Run::Gp, Run::R];

/// `p_rgh`'s controls for `run` on `fx`. P, G and Gp at 1e-11, where every
/// corrector of every run iterated in the tanks the review measured (at the
/// brief's 1e-9 the third corrector began below the tolerance in 4 to 17 of
/// the 25 tank steps; SPEC-LIT 20.10). R at 1e-13, but at 1e-12 on G-B's
/// sealed box: its pinned system does not reach 1e-13 by convergence - R
/// took 640 iterations a corrector there against 127 at 1e-12, and landed
/// 1.9e-8 (p_rgh) from where 1e-9, 1e-11 and 1e-12 agree to 2e-14 (at 1e-14,
/// 2.0e-1, most solves stopping at maxIter). Under `single` every solve is at
/// the house single input, 1e-6 in at most 100 sweeps.
fn p_solver(run: Run, fx: Fixture) -> SolverControls {
    let r_tol = if fx == Fixture::Marangoni { 1e-12 } else { 1e-13 };
    let (solver, precon, tol, max_iter): (LinearSolverKind, Preconditioner, f64, Label) = match run {
        Run::P => (LinearSolverKind::PCG, Preconditioner::Dic, 1e-11, 2000),
        Run::G => (LinearSolverKind::Gamg, Preconditioner::Diagonal, 1e-11, 2000),
        Run::Gp => (LinearSolverKind::PCG, Preconditioner::Gamg, 1e-11, 2000),
        Run::R => (LinearSolverKind::PCG, Preconditioner::Dic, r_tol, 20000),
    };
    let single = cfg!(feature = "single");
    SolverControls {
        solver,
        precon,
        tolerance: if single { 1e-6 } else { tol as Scalar },
        rel_tol: 0.0,
        max_iter: if single { 100 } else { max_iter },
        check_interval: 1,
        ..SolverControls::default()
    }
}

/// Every row of a gate; the misses fail the test after the last row.
#[derive(Default)]
struct Rows {
    missed: Vec<String>,
}

impl Rows {
    /// Row A (class P): asserted in f64; printed, not gated, under `single`.
    fn a(&mut self, gate: &str, row: &str, v: f64, tol: f64) {
        if cfg!(feature = "single") {
            println!("[20.10] {gate} {row}: {v:.4e} (tol {tol:.4e}) single (printed, not gated)");
            return;
        }
        println!("[20.10] {gate} {row}: {v:.4e} (tol {tol:.4e})");
        if !(v <= tol) {
            println!("[20.10] MISSED: {gate} {row}: {v:e} > {tol:e}");
            self.missed.push(format!("{gate} {row}: {v:e} > {tol:e}"));
        }
    }

    /// Row D: asserted in both builds.
    fn d(&mut self, gate: &str, row: &str, ok: bool, what: &str) {
        println!("[20.10] {gate} {row}: {what} ({})", if ok { "holds" } else { "fails" });
        if !ok {
            println!("[20.10] MISSED: {gate} {row}: {what}");
            self.missed.push(format!("{gate} {row}: {what}"));
        }
    }

    /// Every row has been printed; the collected misses fail the test.
    fn finish(self) {
        assert!(self.missed.is_empty(), "[20.10] {} rows missed: {:?}", self.missed.len(), self.missed);
    }
}

/// Runs that stopped with an error: each printed; under `single` printed
/// MISSED (the test then returns), in f64 a failure naming every one.
fn stopped(gate: &str, errs: &[(Run, String)]) {
    for (run, e) in errs {
        if cfg!(feature = "single") {
            println!("[20.10] MISSED: {gate} single build: {run:?}: {e}");
        } else {
            println!("[20.10] {gate} {run:?} stopped: {e}");
        }
    }
    assert!(cfg!(feature = "single"), "{gate}: {} run(s) stopped: {errs:?}", errs.len());
}

/// What a gate's fixture adds to the open tank, or Gate 87-W's box.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Fixture {
    /// G-A.
    Tank,
    /// G-C: the energy equation and `nu_t = 1e-5` m^2/s.
    TankEnergyNut,
    /// G-D: Merkle cavitation.
    TankMerkle,
    /// G-B.
    Marangoni,
}

/// What one run leaves after its last step, in f64.
struct Out {
    u: Vec<Vec3>,
    p: Vec<f64>,
    a: Vec<f64>,
    t: Option<Vec<f64>>,
    /// `p_rgh` iterations of each step's last corrector - the one solve
    /// `VofPerformance` reports - as a mean over the steps. Not a step's
    /// cost: the earlier correctors take most of the iterations, so the cost
    /// is the wall time.
    iters: f64,
    wall_per_step: f64,
    /// builds, re-gathers, mean re-gather ms, levels.
    gamg: Option<(usize, usize, f64, Option<Vec<usize>>)>,
    mdot_max: Option<f64>,
    band_ux: f64,
}

const NAMES: [&str; 6] = ["xMin", "xMax", "yMin", "yMax", "zMin", "zMax"];

/// One entry per patch: `wall` on the walls, `top` on yMax (the tank's
/// open top; a wall in the box), `empty` on z.
fn per_patch(wall: PatchFieldSpec, top: PatchFieldSpec) -> Vec<(&'static str, PatchFieldSpec)> {
    NAMES
        .iter()
        .enumerate()
        .map(|(i, p)| (*p, if i < 3 { wall.clone() } else if i == 3 { top.clone() } else { ps("empty") }))
        .collect()
}

/// The open tank of L-G2's fixture (i): 30 x 18 cells over 0.25 x 0.15 m,
/// water in `x < 0.05, y < 0.1`, water/air, `sigma` 0.0728, `g = (0, -9.81,
/// 0)`, `c_alpha` 1, `dt` 2e-4, three correctors, `p_rgh` 0 on the top.
fn tank_mesh() -> Result<HostMesh> {
    blockgen::build_mesh(&box_spec(
        [30, 18, 1],
        [0.0, 0.0, 0.0],
        [0.25, 0.15, 0.25 / 30.0],
        ["wall", "wall", "wall", "patch", "empty", "empty"],
    ))
}

/// Gate 87-W's box: 64 x 64 cells over the unit square, four walls.
fn box_mesh() -> Result<HostMesh> {
    let h = 1.0 / 64.0;
    blockgen::build_mesh(&box_spec([64, 64, 1], [0.0, 0.0, 0.0], [1.0, 1.0, h], ["wall", "wall", "wall", "wall", "empty", "empty"]))
}

/// One run of `fx` with `p_rgh` by `run`. A setup error is `Err`; an error
/// raised while stepping is `Ok(Err(text))`.
fn one_run(gpu: &Gpu, fx: Fixture, run: Run) -> Result<std::result::Result<Out, String>> {
    let marangoni = fx == Fixture::Marangoni;
    let hm = if marangoni { box_mesh()? } else { tank_mesh()? };
    let m = GpuMesh::upload(gpu, &hm)?;
    let props = if marangoni {
        VofProperties { rho1: 1000.0, rho2: 1.0, mu1: 0.1, mu2: 0.01, sigma: 0.05, g: Vec3::ZERO, c_alpha: 0.0 }
    } else {
        VofProperties {
            rho1: 998.2,
            rho2: 1.2,
            mu1: 1.002e-3,
            mu2: 1.8e-5,
            sigma: 0.0728,
            g: Vec3::new(0.0, -9.81, 0.0),
            c_alpha: 1.0,
        }
    };
    let (dt, n_corr, steps): (Scalar, Label, usize) = if marangoni { (1e-4, 2, 40) } else { (2e-4, 3, 25) };
    let ctrl = VofControls {
        delta_t: dt,
        n_correctors: n_corr,
        u_solver: tight(),
        p_solver: p_solver(run, fx),
        sn_grad: fv::SnGradScheme::Uncorrected,
        ..VofControls::default()
    };
    let mut vof = Vof::new(gpu, &hm, &m, props, ctrl)?;
    if fx == Fixture::TankEnergyNut {
        let th = VofThermal {
            cp1: 4182.0,
            cp2: 1007.0,
            kappa1: 0.598,
            kappa2: 0.0257,
            prt: 0.85,
            div_scheme: fv::DivScheme::Upwind,
            t_solver: tight(),
            ..VofThermal::default()
        };
        vof.enable_energy(gpu, th)?;
    }
    if fx == Fixture::TankMerkle {
        let merkle = PhaseChangeModel::Merkle { p_sat: 1000.0, u_inf: 1.0, t_inf: 1e-3, c_c: 1e-7, c_v: 2e-11 };
        vof.enable_phase_change(gpu, merkle)?;
    }

    let h = 1.0 / 64.0;
    let a0: Vec<Scalar> = hm
        .c
        .iter()
        .map(|c| {
            if marangoni {
                0.5 * (1.0 - ((c.y - 0.5) / (2.0 * h)).tanh())
            } else if c.x < 0.05 && c.y < 0.1 {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let zg = ps("zeroGradient");
    let raw_alpha = raw_scalar("alpha", per_patch(zg.clone(), zg.clone()), a0);
    setup_scalar_field_with(gpu, vof.alpha_mut(), &raw_alpha, &hm, BcInputs::default())?;
    let u_top = if marangoni { fixed_value_v(Vec3::ZERO) } else { zg.clone() };
    let raw = raw_u(per_patch(fixed_value_v(Vec3::ZERO), u_top), Vec3::ZERO);
    setup_vector_field_with(gpu, vof.u_mut(), &raw, &hm, BcInputs::default())?;
    let p_top = if marangoni { zg.clone() } else { fixed_value(0.0) };
    let raw_p = raw_scalar("p_rgh", per_patch(zg.clone(), p_top), vec![0.0; hm.n_cells]);
    setup_scalar_field_with(gpu, vof.p_rgh_mut(), &raw_p, &hm, BcInputs::default())?;
    if fx == Fixture::TankEnergyNut {
        // Water 300 K, air 320 K; the walls zeroGradient, the top 320 K.
        let t0: Vec<Scalar> = raw_alpha.internal.iter().map(|&a| if a > 0.5 { 300.0 } else { 320.0 }).collect();
        let raw_t = raw_scalar("T", per_patch(zg.clone(), fixed_value(320.0)), t0);
        setup_scalar_field_with(gpu, vof.temperature_mut().expect("enable_energy allocates T"), &raw_t, &hm, BcInputs::default())?;
    }
    if marangoni {
        // Gate 87-W's model, driven by T = x on cells and boundary faces.
        let model = MarangoniModel { sigma0: 0.05, dsigma_dt: 2e-4, t0: 0.0, sigma_min: 0.0 };
        vof.set_marangoni(gpu, model)?;
        let cells: Vec<Scalar> = hm.c.iter().map(|c| c.x).collect();
        let faces: Vec<Scalar> = hm.b_cf.iter().map(|c| c.x).collect();
        let f = vof.marangoni_temperature_mut().expect("the model is on");
        gpu.write(&mut f.f, &cells)?;
        gpu.write(&mut f.bf, &faces)?;
    }
    vof.initialise(gpu)?;

    // `nu_t` of 1e-5 m^2/s on cells and boundary faces, `calculated`: the
    // `laminar_nut` shape of `tests/vof_ras.rs` with the value written in.
    let nut = if fx == Fixture::TankEnergyNut {
        let mut f = ofgpu::GpuScalarField::zeros(gpu, &m, "nut")?;
        let (nf, nb) = (f.f.len(), f.bf.len());
        gpu.write(&mut f.f, &vec![1e-5 as Scalar; nf])?;
        gpu.write(&mut f.bf, &vec![1e-5 as Scalar; nb])?;
        gpu.write(&mut f.bc_kind, &vec![BcKind::Calculated as i32; hm.n_boundary_faces])?;
        Some(f)
    } else {
        None
    };

    gpu.sync()?;
    let clock = Instant::now();
    let mut iters = 0usize;
    for k in 0..steps {
        let r = match &nut {
            None => vof.step(gpu, dt),
            Some(f) => vof.step_with_nut(gpu, dt, f),
        };
        match r {
            Ok(perf) => iters += perf.p_rgh.n_iterations,
            Err(e) => return Ok(Err(format!("step {} of {steps}: {e}", k + 1))),
        }
    }
    gpu.sync()?;
    let wall_per_step = clock.elapsed().as_secs_f64() / steps as f64;

    let n = hm.n_cells;
    let u: Vec<Vec3> = gpu.download(&vof.u().f)?[..n].to_vec();
    let p: Vec<f64> = gpu.download(&vof.p_rgh().f)?[..n].iter().map(|&v| w64(v)).collect();
    let a: Vec<f64> = gpu.download(&vof.alpha().f)?[..n].iter().map(|&v| w64(v)).collect();
    let t = match vof.temperature() {
        Some(f) => Some(gpu.download(&f.f)?[..n].iter().map(|&v| w64(v)).collect::<Vec<f64>>()),
        None => None,
    };
    let mdot_max = match vof.mass_transfer_rate() {
        Some(b) => Some(gpu.download(b)?[..n].iter().fold(0.0_f64, |m, &v| m.max(w64(v).abs()))),
        None => None,
    };
    // Gate 87-W's quantity: the mean x-velocity weighted by alpha (1 - alpha).
    let (num, den) = (0..n).fold((0.0_f64, 0.0_f64), |(s, w), c| {
        let band = a[c] * (1.0 - a[c]);
        (s + band * w64(u[c].x), w + band)
    });
    let gamg = vof.p_rgh_gamg().map(|b| {
        let mean = if b.regathers() == 0 { 0.0 } else { 1e3 * b.regather_secs() / b.regathers() as f64 };
        (b.builds(), b.regathers(), mean, b.sizes())
    });
    Ok(Ok(Out {
        u,
        p,
        a,
        t,
        iters: iters as f64 / steps as f64,
        wall_per_step,
        gamg,
        mdot_max,
        band_ux: if den > 0.0 { num / den } else { 0.0 },
    }))
}

/// `max_c |x_c - r_c| / scale`.
fn rel(x: &[f64], r: &[f64], scale: f64) -> f64 {
    x.iter().zip(r).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs())) / scale
}

/// `max - min` of `r`.
fn range(r: &[f64]) -> f64 {
    r.iter().cloned().fold(f64::MIN, f64::max) - r.iter().cloned().fold(f64::MAX, f64::min)
}

/// The gate: four runs of `fx`, Row A against R on every field, Row D, the
/// cost lines.
fn gate(gate: &str, fx: Fixture) -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let (mut outs, mut errs) = (Vec::new(), Vec::new());
    for run in RUNS {
        match one_run(&gpu, fx, run)? {
            Ok(o) => outs.push((run, o)),
            Err(e) => errs.push((run, e)),
        }
    }
    if !errs.is_empty() {
        stopped(gate, &errs);
        return Ok(());
    }
    let of = |run: Run| &outs.iter().find(|(r, _)| *r == run).expect("every run is here").1;
    let r = of(Run::R);
    let umax = r.u.iter().fold(0.0_f64, |m, v| m.max(w64(v.mag())));
    let ux = |o: &Out| -> Vec<[f64; 3]> { o.u.iter().map(|v| [w64(v.x), w64(v.y), w64(v.z)]).collect() };
    let ur = ux(r);
    let e_u = |o: &Out| {
        ux(o).iter().zip(&ur).fold(0.0_f64, |m, (a, b)| {
            m.max(((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt())
        }) / umax
    };
    let mut fields: Vec<(&str, Box<dyn Fn(&Out) -> f64>)> = vec![
        ("U", Box::new(e_u)),
        ("p_rgh", Box::new(|o: &Out| rel(&o.p, &r.p, range(&r.p)))),
        ("alpha", Box::new(|o: &Out| rel(&o.a, &r.a, 1.0))),
    ];
    if let Some(tr) = &r.t {
        fields.push(("T", Box::new(move |o: &Out| rel(o.t.as_ref().expect("T"), tr, range(tr)))));
    }

    let mut rows = Rows::default();
    for (q, e) in &fields {
        let ep = e(of(Run::P));
        println!("[20.10] {gate} e_P^{q}: {ep:.4e}");
        for run in [Run::G, Run::Gp] {
            rows.a(gate, &format!("A e_{run:?}^{q}"), e(of(run)), 10.0 * ep + roundoff_tol(1e-12));
        }
    }

    for (run, o) in &outs {
        let finite = o.u.iter().all(|v| v.x.is_finite() && v.y.is_finite() && v.z.is_finite())
            && o.p.iter().chain(&o.a).chain(o.t.iter().flatten()).all(|v| v.is_finite());
        rows.d(gate, &format!("D {run:?} finite"), finite, "every field finite");
        let tail = match &o.gamg {
            Some((b, rg, ms, sizes)) => {
                if matches!(run, Run::G | Run::Gp) {
                    let ok = *b == 1 && *rg >= 1;
                    rows.d(gate, &format!("D {run:?} hierarchy"), ok, &format!("builds {b} (want 1), re-gathers {rg} (want >= 1)"));
                }
                format!(", builds {b}, re-gathers {rg}, mean re-gather ms {ms:.3}, levels {sizes:?}")
            }
            None => {
                if matches!(run, Run::G | Run::Gp) {
                    rows.d(gate, &format!("D {run:?} hierarchy"), false, "no p_rgh GAMG backend");
                }
                String::new()
            }
        };
        println!(
            "[20.10] {gate} cost {run:?}: last-corrector p_rgh iterations (the solve VofPerformance reports, mean over the steps) {:.2}, wall s/step {:.4e}{tail}",
            o.iters, o.wall_per_step
        );
        if let Some(md) = o.mdot_max {
            println!("[20.10] {gate} {run:?} max|mdot|: {md:.4e} kg/(m^3 s)");
        }
        if fx == Fixture::Marangoni {
            println!("[20.10] {gate} {run:?} band-mean U_x: {:.6e} m/s", o.band_ux);
        }
    }
    if fx == Fixture::TankMerkle && r.mdot_max == Some(0.0) {
        println!("[20.10] {gate}: max|mdot| is 0 in run R - the fixture did not cavitate; the rows still compare the solves");
    }
    rows.finish();
    Ok(())
}

/// **G-A.** The open-tank dam break, 25 steps of 2e-4 s.
#[test]
fn gamg_on_p_rgh_matches_pcg_on_an_open_dam_break() -> Result<()> {
    gate("G-A", Fixture::Tank)
}

/// **G-B.** Gate 87-W's sealed Marangoni box, 40 steps of 1e-4 s, `p_rgh`
/// pinned. P is PCG + DIC, not Gate 87-W's own PBiCGStab + diagonal: that
/// solve is fragile to ulp-level wall values (docs/17 A176), and a reference
/// must not be.
#[test]
#[cfg_attr(feature = "single", ignore = "Gate 87-W's fixture: the alpha Courant number overflows in f32 (VAL-81, SPEC-LIT 112.3)")]
fn gamg_on_p_rgh_matches_pcg_on_gate_87w_sealed_marangoni_box() -> Result<()> {
    gate("G-B", Fixture::Marangoni)
}

/// **G-C.** G-A with the energy equation and a prescribed eddy viscosity of
/// 1e-5 m^2/s: VOF-03's `mu_eff` path and VOF-04's energy path together.
#[test]
fn gamg_on_p_rgh_matches_pcg_with_the_energy_equation_and_an_eddy_viscosity() -> Result<()> {
    gate("G-C", Fixture::TankEnergyNut)
}

/// **G-D.** G-A with Merkle cavitation (VOF-05 T-P1's wiring values, on a
/// gauge `p_rgh` with the top at 0); each run's `max|mdot|` is printed to
/// show whether the source acted.
#[test]
fn gamg_on_p_rgh_matches_pcg_with_cavitation() -> Result<()> {
    gate("G-D", Fixture::TankMerkle)
}
